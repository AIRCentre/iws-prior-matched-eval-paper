#!/usr/bin/env julia
#
# build_split_manifest.jl — construct the frozen train/dev/lockbox split for iws-3,
# interpolation read (D16/D20/D21/D22), sized per D23.
#
# Atoms, never scenes. A sub-day footprint-overlap glue group, or a lone acquisition,
# is the indivisible unit: genuine pixel near-duplicates never straddle the split,
# while independent recurrences of a hotspot (≥1 day apart) may — which is the
# operational interpolation task. Co-located negatives are unconstrained here (opposite
# label to the hotspot, D22) and carried only as a tag for the later extrapolation read.
#
# Sizing is derived from the recall CI half-width (D23), not hard-coded, and asserted
# against the locked counts. Every structural invariant is checked before a byte is
# written.
#
# The dataset manifest is pinned to S3, not committed (manifest/pin_20260621T120557Z.json).
# Materialise it into manifest/ from that pin before running, e.g.:
#   mcli cp s3ac/wws-jpinelo/iws-classifier/experiments/2026-06_prior-aware-retrain/manifest/dataset_manifest_20260621T120557Z.csv experiments/2026-06_prior-aware-retrain/manifest/
#
# Run on the webtop under the iteration analysis env:
#   cd /config/repos/iws-classifier-lab
#   /config/.julia/juliaup/julia-1.10.11+0.x64.linux.gnu/bin/julia \
#     --project=experiments/2026-06_prior-aware-retrain/analysis \
#     experiments/2026-06_prior-aware-retrain/scripts/build_split_manifest.jl

using CSV, DataFrames, StableRNGs, JSON3

const PIN  = "20260621T120557Z"
const SEED = 11

# Operational prior the test splits are held at (D05).
const PRIOR = 0.05
# Recall confidence interval: two-sided 95% normal, half-width 0.02, both partitions (D23).
const Z = 1.96
const HALFWIDTH = 0.02
const RECALL_LOCKBOX = 0.80   # max-variance floor; worst-case guarantee across [0.80, 1] (D08)
const RECALL_DEV     = 0.90   # expected operating recall; leaner steer (D23)

# Expectations from the locked dataset (D17) — assertions, not inputs.
const N_TOTAL = 133_610
const N_POS   = 6_868
const N_NEG   = 126_742
const PRIOR_TOL = 0.001       # realised prior lands on 0.05 at 19×; this only trips on a gross error

const EXP = "/config/repos/iws-classifier-lab/experiments/2026-06_prior-aware-retrain"

manifest_path  = joinpath(EXP, "manifest", "dataset_manifest_$(PIN).csv")
hotspot_path   = joinpath(EXP, "results",  "positives_hotspot_id_$(PIN).csv")
pos_glue_path  = joinpath(EXP, "results",  "2c_pos_subday_edges.csv")
neg_glue_path  = joinpath(EXP, "results",  "2c_neg_subday_edges.csv")
colocated_path = joinpath(EXP, "results",  "2c_neg_colocated_ids.csv")

out_manifest = joinpath(EXP, "manifest", "split_manifest_$(PIN).csv")
out_sizing   = joinpath(EXP, "results",  "split_sizing_basis_$(PIN).json")

# ---- helpers ---------------------------------------------------------------------

# Sample size for a proportion CI at half-width h: n = ceil(z² p(1-p) / h²).
ci_n(z, p, h) = ceil(Int, z^2 * p * (1 - p) / h^2)

# Connected components over an undirected edge list, returned as group-id per vertex.
# Vertices with no edge get their own singleton group. Path-compressed union-find.
function components(edges::Vector{Tuple{Int,Int}}, vertices::Vector{Int})
    parent = Dict{Int,Int}(v => v for v in vertices)
    root(x) = (while parent[x] != x; parent[x] = parent[parent[x]]; x = parent[x]; end; x)
    for (a, b) in edges
        @assert haskey(parent, a) && haskey(parent, b) "glue edge references an id outside its class: ($a,$b)"
        ra, rb = root(a), root(b)
        ra != rb && (parent[ra] = rb)
    end
    Dict(v => root(v) for v in vertices)
end

# Fisher–Yates in place, driven only by rand(rng)::Float64. The shuffle order then
# depends on nothing but the StableRNG stream (version-stable by contract) and this
# loop — not on Base's randperm/shuffle internals, which are free to change.
function stable_shuffle!(rng, v::AbstractVector)
    n = length(v)
    @inbounds for i in n:-1:2
        j = floor(Int, rand(rng) * i) + 1   # uniform on 1:i, since 0 ≤ rand < 1
        v[i], v[j] = v[j], v[i]
    end
    return v
end

# ---- load ------------------------------------------------------------------------

println("== loading inputs (pin $PIN) ==")
man = CSV.read(manifest_path, DataFrame; types = Dict(:serial_id => Int, :label => Int))
@assert nrow(man) == N_TOTAL "manifest has $(nrow(man)) rows, expected $N_TOTAL"
@assert allunique(man.serial_id) "duplicate serial_id in manifest"

hot = CSV.read(hotspot_path, DataFrame; types = Dict(:serial_id => Int, :hotspot_id => Int))
pos_edges = CSV.read(pos_glue_path, DataFrame; types = Dict(:aid => Int, :bid => Int))
neg_edges = CSV.read(neg_glue_path, DataFrame; types = Dict(:aid => Int, :bid => Int))
coloc = CSV.read(colocated_path, DataFrame; types = Dict(:neg_id => Int))

pos_ids = man.serial_id[man.label .== 1]
neg_ids = man.serial_id[man.label .== 0]
@assert length(pos_ids) == N_POS "positives $(length(pos_ids)), expected $N_POS"
@assert length(neg_ids) == N_NEG "negatives $(length(neg_ids)), expected $N_NEG"

hotspot_of = Dict(r.serial_id => r.hotspot_id for r in eachrow(hot))
@assert Set(pos_ids) == Set(keys(hotspot_of)) "positive set and hotspot_id set disagree"

colocated = Set(coloc.neg_id)
println("   positives $N_POS  negatives $N_NEG  hotspots $(length(unique(values(hotspot_of))))  co-located negs $(length(colocated))")

# ---- atoms -----------------------------------------------------------------------
# A positive atom is a sub-day glue group or a lone positive; same for negatives.

pos_group = components([(r.aid, r.bid) for r in eachrow(pos_edges)], pos_ids)
neg_group = components([(r.aid, r.bid) for r in eachrow(neg_edges)], neg_ids)

# Roll members up by group root. glue_id is set only for multi-member atoms (the
# straddle assertion keys on it); lone scenes carry no glue_id.
function atoms_by_group(group::Dict{Int,Int})
    members = Dict{Int,Vector{Int}}()
    for (v, g) in group
        push!(get!(members, g, Int[]), v)
    end
    atoms = [sort(m) for m in values(members)]
    sort!(atoms; by = first)          # canonical order so the seeded shuffle reproduces
    return atoms
end

pos_atoms = atoms_by_group(pos_group)
neg_atoms = atoms_by_group(neg_group)

# A positive glue atom must sit within one hotspot — sub-day glue is footprint overlap,
# so both scenes share a hotspot. Anything else means the glue and the hotspot grouping
# disagree, which would let a near-duplicate cross hotspots; refuse to proceed.
for a in pos_atoms
    length(a) > 1 && @assert length(unique(hotspot_of[s] for s in a)) == 1 "positive glue atom spans >1 hotspot: $a"
end

# ---- reserve, then draw (positives) ----------------------------------------------
# Per hotspot: a multi-atom hotspot reserves one atom to train so every recurring
# hotspot is represented in training (D16); the rest are test-eligible. A singleton
# hotspot (one scene) is test-eligible and tagged. A multi-scene hotspot that is a
# single glue atom cannot split without straddling the glue, so it is forced to train.

rng = StableRNG(SEED)

# Index atoms by hotspot, in a canonical order so RNG consumption is deterministic.
atoms_of_hotspot = Dict{Int,Vector{Vector{Int}}}()
for a in pos_atoms
    h = hotspot_of[a[1]]
    push!(get!(atoms_of_hotspot, h, Vector{Int}[]), a)
end
for h in keys(atoms_of_hotspot)
    sort!(atoms_of_hotspot[h]; by = first)            # canonical atom order within hotspot
end

singleton_pos = Set{Int}()        # scenes in a one-scene hotspot (tagged is_singleton)
train_pos     = Set{Int}()        # reserved + forced-to-train scenes
eligible_atoms = Vector{Vector{Int}}()

for h in sort(collect(keys(atoms_of_hotspot)))
    atoms = atoms_of_hotspot[h]
    n_scenes = sum(length, atoms)
    if n_scenes == 1
        union!(singleton_pos, atoms[1])
        push!(eligible_atoms, atoms[1])
    elseif length(atoms) == 1
        union!(train_pos, atoms[1])                   # one glue atom, can't split → train
    else
        keep = floor(Int, rand(rng) * length(atoms)) + 1   # reserve one atom to train
        for (k, a) in enumerate(atoms)
            k == keep ? union!(train_pos, a) : push!(eligible_atoms, a)
        end
    end
end

sort!(eligible_atoms; by = first)     # canonical order before the seeded shuffle
stable_shuffle!(rng, eligible_atoms)

n_lockbox = ci_n(Z, RECALL_LOCKBOX, HALFWIDTH)
n_dev     = ci_n(Z, RECALL_DEV,     HALFWIDTH)
@assert n_lockbox == 1537 "lockbox sizing drifted: got $n_lockbox"
@assert n_dev == 865 "dev sizing drifted: got $n_dev"

# Draw whole atoms until each target is met; a size-2 atom may overshoot a target by one.
lockbox_pos, dev_pos = Set{Int}(), Set{Int}()
for a in eligible_atoms
    if length(lockbox_pos) < n_lockbox
        union!(lockbox_pos, a)
    elseif length(dev_pos) < n_dev
        union!(dev_pos, a)
    else
        union!(train_pos, a)
    end
end

# ---- draw (negatives) ------------------------------------------------------------
# Free pool (interpolation read, D22): co-located negatives are unconstrained, only the
# glue atoms must stay intact. Drawn to the operational prior; the surplus is the H2
# training variety pool.

neg_target_lockbox = round(Int, length(lockbox_pos) * (1 - PRIOR) / PRIOR)
neg_target_dev     = round(Int, length(dev_pos)     * (1 - PRIOR) / PRIOR)

stable_shuffle!(rng, neg_atoms)
lockbox_neg, dev_neg = Set{Int}(), Set{Int}()
for a in neg_atoms
    if length(lockbox_neg) < neg_target_lockbox
        union!(lockbox_neg, a)
    elseif length(dev_neg) < neg_target_dev
        union!(dev_neg, a)
    end
end
# everything not drawn into a test split is train; assigned below.

# ---- assemble --------------------------------------------------------------------

function split_of(id)
    (id in lockbox_pos || id in lockbox_neg) && return "lockbox"
    (id in dev_pos     || id in dev_neg)     && return "dev"
    return "train"
end

glue_of(id, group, atoms_index) = haskey(atoms_index, group[id]) ? atoms_index[group[id]] : missing
# Build a glue label only for multi-member atoms, prefixed by class.
function glue_labels(group::Dict{Int,Int}, prefix)
    sizes = Dict{Int,Int}()
    for g in values(group); sizes[g] = get(sizes, g, 0) + 1; end
    Dict(id => (sizes[group[id]] > 1 ? "$(prefix):$(group[id])" : missing) for id in keys(group))
end
pos_glue_label = glue_labels(pos_group, "pos")
neg_glue_label = glue_labels(neg_group, "neg")

rows = DataFrame(serial_id = Int[], label = Int[], split = String[],
                 hotspot_id = Union{Int,Missing}[], is_singleton = Union{Bool,Missing}[],
                 glue_group = Union{String,Missing}[], neg_colocated = Union{Bool,Missing}[])

for r in eachrow(man)
    id = r.serial_id
    if r.label == 1
        push!(rows, (id, 1, split_of(id), hotspot_of[id], id in singleton_pos,
                     get(pos_glue_label, id, missing), missing))
    else
        push!(rows, (id, 0, split_of(id), missing, missing,
                     get(neg_glue_label, id, missing), id in colocated))
    end
end

# ---- assertions before any write -------------------------------------------------

println("== assertions ==")
@assert nrow(rows) == N_TOTAL
@assert allunique(rows.serial_id)
@assert Set(rows.split) ⊆ Set(["train", "dev", "lockbox"])

# Class counts intact.
@assert sum(rows.label) == N_POS
@assert sum(rows.label .== 0) == N_NEG

# No glue group straddles a split boundary.
for sub in groupby(dropmissing(rows, :glue_group), :glue_group)
    @assert length(unique(sub.split)) == 1 "glue group $(sub.glue_group[1]) straddles splits"
end

# Every multi-acquisition hotspot keeps ≥1 positive in train.
hot_train = Dict{Int,Bool}()
for r in eachrow(rows)
    r.label == 1 || continue
    h = r.hotspot_id
    hot_train[h] = get(hot_train, h, false) || (r.split == "train")
end
hot_scenes = Dict{Int,Int}()
for id in pos_ids; h = hotspot_of[id]; hot_scenes[h] = get(hot_scenes, h, 0) + 1; end
for (h, n) in hot_scenes
    n > 1 && @assert hot_train[h] "multi-acquisition hotspot $h has no training acquisition"
end

# Positive targets met (floor), overshoot at most one (max atom size − 1).
@assert n_lockbox <= length(lockbox_pos) <= n_lockbox + 1 "lockbox positives $(length(lockbox_pos))"
@assert n_dev     <= length(dev_pos)     <= n_dev + 1     "dev positives $(length(dev_pos))"

# is_singleton tags exactly the one-scene hotspots.
for r in eachrow(rows)
    r.label == 1 || continue
    @assert coalesce(r.is_singleton, false) == (hot_scenes[r.hotspot_id] == 1) "is_singleton mismatch at $(r.serial_id)"
end

# Realised test-split prior within tolerance of the operational prior.
function realised_prior(split)
    sl = rows[rows.split .== split, :]
    sum(sl.label) / nrow(sl)
end
p_lockbox, p_dev = realised_prior("lockbox"), realised_prior("dev")
@assert abs(p_lockbox - PRIOR) <= PRIOR_TOL "lockbox prior $p_lockbox"
@assert abs(p_dev     - PRIOR) <= PRIOR_TOL "dev prior $p_dev"

# ---- write -----------------------------------------------------------------------

counts(split) = (
    pos = sum(rows[rows.split .== split, :label]),
    neg = sum(rows[rows.split .== split, :label] .== 0),
    n   = nrow(rows[rows.split .== split, :]),
)
cl, cd, ct = counts("lockbox"), counts("dev"), counts("train")
n_singletons(split) = sum((rows.split .== split) .& coalesce.(rows.is_singleton, false))

println("== realised ==")
println("   lockbox  pos $(cl.pos)  neg $(cl.neg)  prior $(round(p_lockbox; digits=4))  singletons $(n_singletons("lockbox"))")
println("   dev      pos $(cd.pos)  neg $(cd.neg)  prior $(round(p_dev; digits=4))  singletons $(n_singletons("dev"))")
println("   train    pos $(ct.pos)  neg $(ct.neg)")

CSV.write(out_manifest, rows)

sizing = Dict(
    "pin" => PIN, "seed" => SEED, "prior" => PRIOR, "z" => Z, "halfwidth" => HALFWIDTH,
    "read" => "interpolation",
    "lockbox" => Dict("recall_p" => RECALL_LOCKBOX, "n_target" => n_lockbox, "pos" => cl.pos,
                      "neg_target" => neg_target_lockbox, "neg" => cl.neg,
                      "prior_realised" => p_lockbox, "singletons" => n_singletons("lockbox")),
    "dev" => Dict("recall_p" => RECALL_DEV, "n_target" => n_dev, "pos" => cd.pos,
                  "neg_target" => neg_target_dev, "neg" => cd.neg,
                  "prior_realised" => p_dev, "singletons" => n_singletons("dev")),
    "train" => Dict("pos" => ct.pos, "neg" => ct.neg),
    "totals" => Dict("scenes" => N_TOTAL, "pos" => N_POS, "neg" => N_NEG),
)
open(out_sizing, "w") do io
    JSON3.pretty(io, sizing)
end

println("== written ==")
println("   $out_manifest")
println("   $out_sizing")
