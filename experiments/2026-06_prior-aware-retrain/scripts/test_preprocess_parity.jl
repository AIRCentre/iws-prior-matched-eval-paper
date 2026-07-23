# Gating test for data.jl piece 2: the tile store and the balanced sampler (S6, iws-1). Runs
# AFTER build_tilestore.jl. Parity (store slice == fresh fetch + preprocess) and the
# serial_id -> slice bijection are the load-bearing checks — a silent mis-map here would
# corrupt all twenty runs. The sampler checks cover composition, determinism, pool restriction
# and within-epoch coverage. Touches the DB and bucket read-only, for the parity sample only.
#
#   julia --project=<harness> test_preprocess_parity.jl [STORE_DIR]

using Test, Random

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "model.jl"))
include(joinpath(SRC, "preprocess.jl"))
include(joinpath(SRC, "data.jl"))

const STORE_DIR = isempty(ARGS) ? "/config/projects/iws-classifier/tilestore" : ARGS[1]
const MANIFEST  = normpath(joinpath(@__DIR__, "..", "manifest", "split_manifest_20260621T120557Z.csv"))
const MCLI = get(ENV, "MCLI", "/usr/local/bin/mcli")
const PG = `psql -h $(ENV["PGHOST"]) -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1 -At`

resolve_one(sid) = strip(read(`$PG -c "SELECT s3_file FROM metadata WHERE serial_id = $sid"`, String))

rows  = load_manifest(MANIFEST)
store = open_tilestore(STORE_DIR)

@testset "store identity" begin
    @test length(store.serials) == 133610
    @test allunique(store.serials)
    @test issorted(store.serials)                  # the build writes serial_id ascending
    @test assert_store(store, rows)
    @test TILE_DIM == INPUT_SIZE[1] == INPUT_SIZE[2]
end

@testset "parity: store == fresh fetch + preprocess" begin
    pos = [r.serial_id for r in rows if r.label == 1]
    neg = [r.serial_id for r in rows if r.label == 0]
    rng = MersenneTwister(11)
    sample = unique(vcat(36850, rand(rng, pos, 4), rand(rng, neg, 4)))
    for sid in sample
        key   = resolve_one(sid)
        fresh = preprocess_image(read(`$MCLI cat iws/iws/$key`))
        @test tile(store, sid) == fresh
    end
end

@testset "stored tiles are valid pixels" begin
    rng = MersenneTwister(23)
    for k in rand(rng, 1:length(store.serials), 1000)
        t = tile(store, store.serials[k])
        @test size(t) == (256, 256)
        @test all(isfinite, t)
        @test all(x -> 0f0 <= x <= 1f0, t)
    end
end

@testset "balanced sampler" begin
    pools = resolve_pools(rows, (variety = :wide, ratio = :balanced), 11)
    s = BalancedSampler(pools.positives, pools.negatives, 11)

    ids, y = next_ids!(s)
    @test length(ids) == 128
    @test y == vcat(ones(Float32, 64), zeros(Float32, 64))
    @test allunique(ids)                                       # no scene twice in a batch
    @test all(in(Set(pools.positives)), ids[1:64])
    @test all(in(Set(pools.negatives)), ids[65:128])

    # determinism: same seed reproduces the stream; a different seed diverges
    @test first(next_ids!(BalancedSampler(pools.positives, pools.negatives, 11))) == ids
    @test first(next_ids!(BalancedSampler(pools.positives, pools.negatives, 23))) != ids

    # within-epoch coverage: one pass over the negatives draws each at most once
    sN = BalancedSampler(pools.positives, pools.negatives, 11)
    seen = Int[]
    for _ in 1:(length(pools.negatives) ÷ 64)
        ids_b, _ = next_ids!(sN)
        append!(seen, ids_b[65:128])
    end
    @test allunique(seen)
end

@testset "next_batch! shape" begin
    pools  = resolve_pools(rows, (variety = :narrow, ratio = :balanced), 11)
    s      = BalancedSampler(pools.positives, pools.negatives, 11)
    x, y   = next_batch!(s, store)
    @test size(x) == (256, 256, 1, 128)
    @test eltype(x) == Float32
    @test length(y) == 128
end
