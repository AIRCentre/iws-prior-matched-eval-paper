# data.jl — manifest-driven data layer for the harness.
#
# Piece 1 (this file so far): load the frozen split manifest, resolve a factorial cell
# to its concrete positive/negative training pools, and assert the loaded manifest
# against the frozen counts. The pixel pipeline and the fixed-1:1 sampler (piece 2)
# build on the pools resolved here. The manifest is the single source of truth for
# counts and split membership (rule 5); nothing here invents a number.

using StableRNGs

const MANIFEST_COLUMNS = ("serial_id", "label", "split", "hotspot_id",
                          "is_singleton", "glue_group", "neg_colocated")

struct ManifestRow
    serial_id::Int
    label::Int
    split::Symbol          # :train, :dev, :lockbox
    is_singleton::Bool
end

# Parse the frozen split manifest. The file is machine-generated and flat — no quoting,
# no embedded commas, no newlines in fields — so a header-checked split on commas is
# enough, and it keeps the harness env free of a CSV dependency. The header assertion
# catches a reordered or renamed column; the count assertions in assert_manifest catch
# anything grosser. We only lift the four fields the harness consumes; hotspot_id,
# glue_group and neg_colocated stay in the manifest for the extrapolation read.
function load_manifest(path::AbstractString)
    rows = ManifestRow[]
    open(path) do io
        header = split(strip(readline(io)), ',')
        Tuple(header) == MANIFEST_COLUMNS ||
            error("manifest header $(Tuple(header)) does not match expected $MANIFEST_COLUMNS")
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            # is_singleton is blank for negatives and non-test positives — the tag only
            # marks one-scene positive hotspots (D24) — so an empty field reads as false.
            singleton = isempty(strip(f[5])) ? false : parse(Bool, strip(f[5]))
            push!(rows, ManifestRow(parse(Int, f[1]), parse(Int, f[2]),
                                    Symbol(f[3]), singleton))
        end
    end
    return rows
end

# Build-time guards (rule 8): refuse to proceed on a manifest that is not the frozen one.
# Totals are D17, split sizes are D24's realised allocation.
function assert_manifest(rows::Vector{ManifestRow})
    @assert count(r -> r.label == 1, rows) == 6868   "positives != 6868 (D17)"
    @assert count(r -> r.label == 0, rows) == 126742 "negatives != 126742 (D17)"
    sizes(s) = (count(r -> r.split === s && r.label == 1, rows),
                count(r -> r.split === s && r.label == 0, rows))
    @assert sizes(:lockbox) == (1537, 29203) "lockbox sizes wrong (D24)"
    @assert sizes(:dev)     == (865, 16435)  "dev sizes wrong (D24)"
    @assert sizes(:train)   == (4466, 81104) "train sizes wrong (D24)"
    return true
end

# Without-replacement sample of k distinct indices from 1:n via a hand-rolled partial
# Fisher–Yates driven only by rand(rng)::Float64 — so the draw depends only on the
# StableRNGs stream and this loop, never on Base's randperm/shuffle, which are free to
# change between Julia versions (D24, D26). Indices come back in draw order.
function stable_sample(rng::StableRNG, n::Integer, k::Integer)
    k <= n || error("cannot draw $k distinct from $n")
    pool = collect(1:n)
    out = Vector{Int}(undef, k)
    for i in 1:k
        j = i + floor(Int, rand(rng) * (n - i + 1))   # uniform in i:n
        pool[i], pool[j] = pool[j], pool[i]
        out[i] = pool[i]
    end
    return out
end

# The training pools for one factorial cell at one seed. Positives are every train-split
# positive (the same in every cell). Negatives are the cell's variety pool drawn from the
# train-split negatives: the full set for :wide, or a per-seed random subset sized to the
# train-positive count for :narrow. The narrow subset is nested within the wide pool, so
# the variety contrast is "more of the same negatives", not a different draw (D26). The
# effective prior is NOT realised here — it is carried entirely by the weighted loss
# (D26) — so the negative count is identical across the two ratio settings at fixed
# variety. Inputs are sorted before any RNG draw so the result depends only on the seed.
function resolve_pools(rows::Vector{ManifestRow}, arm::NamedTuple, seed::Integer)
    train_pos = sort!([r.serial_id for r in rows if r.split === :train && r.label == 1])
    train_neg = sort!([r.serial_id for r in rows if r.split === :train && r.label == 0])
    negatives = if arm.variety === :wide
        train_neg
    elseif arm.variety === :narrow
        k = length(train_pos)
        k <= length(train_neg) ||
            error("narrow pool wants $k negatives, only $(length(train_neg)) available")
        train_neg[stable_sample(StableRNG(seed), length(train_neg), k)]
    else
        error("unknown variety $(arm.variety)")
    end
    return (positives = train_pos, negatives = negatives)
end
