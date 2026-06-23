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

# === piece 2: tile store + balanced sampler ===
#
# The materialise-once tile store and the fixed-1:1 sampler the runs read from. Pixels are
# fetched and preprocessed once into a flat Float32 mmap (build_tilestore.jl); here we open
# it, map serial_id -> slice, and serve class-balanced batches off the per-cell pools
# resolved in piece 1. The store is keyed by serial_id via a sidecar, never by slice
# position, so a re-ordered build cannot silently mis-map — the failure mode that would
# corrupt every run.
#
# Nothing here references Tile/stack_tiles/INPUT_SIZE at parse time, so data.jl still loads
# on its own (piece 1's test includes only this file); preprocess.jl is needed only when a
# pixel actually moves, i.e. when gather_batch/next_batch! are called.

using Mmap

const TILE_DIM = 256                       # the store is (TILE_DIM, TILE_DIM, N); matches INPUT_SIZE

struct TileStore
    blob::Array{Float32,3}                 # mmap, (TILE_DIM, TILE_DIM, N); slice k is tile k
    serials::Vector{Int}                   # serial_id of slice k, in store order
    index::Dict{Int,Int}                   # serial_id -> slice
end

# Open a built store from its directory: the blob plus the serials sidecar. N comes from the
# sidecar and the blob is mmapped to match; a size mismatch is a corrupt or half-built store
# and must not open (a short blob would read garbage past its end).
function open_tilestore(dir::AbstractString)
    blob_path = joinpath(dir, "tiles.f32")
    ser_path  = joinpath(dir, "tiles.serials.txt")
    isfile(blob_path) || error("tile store blob missing: $blob_path")
    isfile(ser_path)  || error("tile store serials sidecar missing: $ser_path")

    serials = parse.(Int, readlines(ser_path))
    n = length(serials)
    allunique(serials) || error("tile store serials are not unique")

    expected = TILE_DIM * TILE_DIM * n * sizeof(Float32)
    fsz = filesize(blob_path)
    fsz == expected ||
        error("tile store blob is $fsz bytes, expected $expected for N=$n — corrupt or half-built")

    blob = open(blob_path, "r") do io
        Mmap.mmap(io, Array{Float32,3}, (TILE_DIM, TILE_DIM, n))
    end
    index = Dict{Int,Int}(s => k for (k, s) in enumerate(serials))
    return TileStore(blob, serials, index)
end

# The store must hold exactly the manifest's scenes — same set, no more, no fewer. Checked
# against the loaded manifest before any run trusts the store (rule 8).
function assert_store(store::TileStore, rows::Vector{ManifestRow})
    want = Set(r.serial_id for r in rows)
    have = Set(store.serials)
    have == want ||
        error("tile store scene set != manifest: " *
              "$(length(setdiff(want, have))) missing, $(length(setdiff(have, want))) extra")
    return true
end

# One tile as a fresh 256x256 Float32 matrix — a copy off the mmap, so the Vector{Tile}
# contract that stack_tiles wants holds and a caller cannot mutate the backing store.
function tile(store::TileStore, serial_id::Integer)::Matrix{Float32}
    k = get(store.index, serial_id, 0)
    k == 0 && error("serial_id $serial_id is not in the tile store")
    return store.blob[:, :, k]
end

# Pack the tiles for a batch of serial_ids into the (W, H, 1, N) array Lux expects.
gather_batch(store::TileStore, serial_ids::AbstractVector{<:Integer}) =
    stack_tiles([tile(store, s) for s in serial_ids])

# A class's serial_ids served in a StableRNG-driven order, reshuffled each epoch. A draw
# never straddles an epoch boundary: if fewer than k remain in the current shuffle we
# reshuffle and serve from the fresh one, so every batch is drawn from a single epoch and is
# therefore duplicate-free, and each epoch visits the whole pool once before repeating — the
# property the wide-pool-traversal gate rests on. The few-scene tail dropped at a boundary is
# reshuffled back in on the next epoch.
mutable struct ClassQueue
    pool::Vector{Int}
    rng::StableRNG
    order::Vector{Int}
    cursor::Int
end

ClassQueue(pool::Vector{Int}, rng::StableRNG) = ClassQueue(pool, rng, Int[], 1)

function draw!(q::ClassQueue, k::Integer)
    k <= length(q.pool) || error("cannot draw $k from a pool of $(length(q.pool))")
    if q.cursor > length(q.order) || length(q.order) - q.cursor + 1 < k
        q.order = q.pool[stable_sample(q.rng, length(q.pool), length(q.pool))]
        q.cursor = 1
    end
    out = q.order[q.cursor:q.cursor + k - 1]
    q.cursor += k
    return out
end

# Fixed-1:1 class-balanced sampler over one cell's pools. Batch composition is held at
# CONTROLS.batch_composition (1:1) regardless of the cell's effective prior — the prior is
# carried by the loss weight, not the batch (D26) — so every cell sees the same per-batch
# class mix and BatchNorm stays comparable. Positive and negative orders run on independent
# StableRNG streams split off the cell seed, so the two classes cycle independently and the
# whole thing is reproducible from the seed alone.
mutable struct BalancedSampler
    pos::ClassQueue
    neg::ClassQueue
    n_pos::Int
    n_neg::Int
end

function BalancedSampler(positives::Vector{Int}, negatives::Vector{Int}, seed::Integer;
                         batch_size::Integer = 128, composition::NTuple{2,Int} = (1, 1))
    units = sum(composition)
    batch_size % units == 0 ||
        error("batch_size $batch_size not divisible by composition sum $units")
    per   = batch_size ÷ units
    n_pos = composition[1] * per
    n_neg = composition[2] * per

    master  = StableRNG(seed)
    pos_rng = StableRNG(rand(master, UInt64))
    neg_rng = StableRNG(rand(master, UInt64))
    return BalancedSampler(ClassQueue(sort(positives), pos_rng),
                           ClassQueue(sort(negatives), neg_rng),
                           n_pos, n_neg)
end

# The next batch as (serial_ids, labels) — positives first, then negatives. No pixels touched
# here, so composition and ordering are testable without the store.
function next_ids!(s::BalancedSampler)
    pos    = draw!(s.pos, s.n_pos)
    neg    = draw!(s.neg, s.n_neg)
    ids    = vcat(pos, neg)
    labels = vcat(ones(Float32, s.n_pos), zeros(Float32, s.n_neg))
    return ids, labels
end

# The next batch as model input: (W, H, 1, batch) tiles and the matching label vector.
function next_batch!(s::BalancedSampler, store::TileStore)
    ids, labels = next_ids!(s)
    return gather_batch(store, ids), labels
end
