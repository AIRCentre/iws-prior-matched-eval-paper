# Gating test for eval.jl (S6, iws-1). CPU-only, no DB, no bucket. score_split is
# what every reported number will flow through, so the primitive itself must be
# trustworthy: right length, scores in [0,1], labels in manifest order within the
# split, and testmode-deterministic (no dropout variance between two calls). The
# metric definitions themselves are gated separately in test_metrics.jl.
#
#   julia --project=<harness> experiments/2026-06_prior-aware-retrain/scripts/test_eval.jl

using Test, Lux

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "model.jl"))        # SAR_CNN, INPUT_SIZE
include(joinpath(SRC, "preprocess.jl"))    # stack_tiles, Tile
include(joinpath(SRC, "data.jl"))          # ManifestRow, TileStore
include(joinpath(SRC, "eval.jl"))          # score_split

# A store with no file behind it; tile content is irrelevant to the primitive's
# contract, so random fill is fine.
function tiny_store(serials)
    n = length(serials)
    blob  = rand(Float32, 256, 256, n)
    index = Dict(s => k for (k, s) in enumerate(serials))
    return TileStore(blob, collect(serials), index)
end

# 20 scenes: 10 train, 10 dev with alternating labels so the order check has teeth.
serials = collect(1:20)
store   = tiny_store(serials)
rows = vcat([ManifestRow(s, s % 2, :train, false) for s in 1:10],
            [ManifestRow(s, s % 2, :dev,   false) for s in 11:20])

model = SAR_CNN()
ps, st = Lux.setup(StableRNG(11), model)

@testset "score_split contract" begin
    scores, labels = score_split(model, ps, st, rows, store, :dev;
                                 device = cpu_device(), batch_size = 4)
    dev_rows = [r for r in rows if r.split === :dev]
    @test length(scores) == length(dev_rows)
    @test all(0f0 .<= scores .<= 1f0)                       # sigmoid output
    @test labels == [r.label for r in dev_rows]             # manifest order preserved
    @test eltype(scores) == Float32
end

@testset "testmode determinism" begin
    s1, _ = score_split(model, ps, st, rows, store, :dev; device = cpu_device(), batch_size = 4)
    s2, _ = score_split(model, ps, st, rows, store, :dev; device = cpu_device(), batch_size = 7)
    @test s1 == s2                                          # no dropout noise; batching is irrelevant to the result
end

@testset "empty split errors" begin
    @test_throws ErrorException score_split(model, ps, st, rows, store, :lockbox;
                                            device = cpu_device())
end
