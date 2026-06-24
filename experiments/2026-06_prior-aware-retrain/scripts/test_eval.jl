# Gating test for eval.jl (S6, iws-1). CPU-only, no DB, no bucket. score_split is
# what every reported number will flow through, so the primitive itself must be
# trustworthy: right length, scores in [0,1], labels in manifest order within the
# split, and testmode-deterministic (no dropout variance between two calls). The
# metric definitions themselves are gated separately in test_metrics.jl; the reporting
# layer on top of score_split (project_metrics, evaluate_model, write_run_record) is
# gated below.
#
#   julia --project=<harness> experiments/2026-06_prior-aware-retrain/scripts/test_eval.jl

using Test, Lux

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "model.jl"))        # SAR_CNN, INPUT_SIZE
include(joinpath(SRC, "preprocess.jl"))    # stack_tiles, Tile
include(joinpath(SRC, "data.jl"))          # ManifestRow, TileStore
include(joinpath(SRC, "metrics.jl"))       # roc_auc, average_precision, precision_at_recall, confusion
include(joinpath(SRC, "eval.jl"))          # score_split + reporting layer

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

@testset "project_metrics" begin
    @test project_metrics(0.8, 0.0, 0.05).precision == 1.0        # no false positives -> perfect precision
    @test project_metrics(0.0, 0.0, 0.5).precision == 0.0         # nothing called positive
    let m = project_metrics(0.8, 0.1, 0.5)
        @test m.recall == 0.8
        @test m.precision ≈ 0.4 / 0.45
    end
    # raising the prior raises precision at fixed rates; recall is prior-free
    @test project_metrics(0.8, 0.1, 0.5).precision > project_metrics(0.8, 0.1, 0.05).precision
    @test project_metrics(0.8, 0.1, 0.5).recall == project_metrics(0.8, 0.1, 0.05).recall
end

@testset "evaluate_model bundle" begin
    b = evaluate_model(model, ps, st, rows, store, :dev; device = cpu_device(), batch_size = 4)
    dev_rows = [r for r in rows if r.split === :dev]
    @test b.split === :dev
    @test b.n == length(dev_rows)
    @test b.n_pos == count(r -> r.label == 1, dev_rows)
    @test 0.0 <= b.threshold <= 1.0
    @test b.tpr >= 0.80                                     # operating point honours the recall floor
    @test b.operational.recall == b.tpr                    # recall is the TPR at the operating point ...
    @test b.balanced.recall == b.tpr                       #   ... and prior-free
    @test b.balanced.precision >= b.operational.precision  # π 0.5 >= ~0.05 at fixed rates
    @test length(b.ids) == b.n == length(b.scores) == length(b.labels)
    # given-threshold path: same threshold in -> identical operating-point metrics out
    b2 = evaluate_model(model, ps, st, rows, store, :dev; threshold = b.threshold, device = cpu_device())
    @test b2.operational == b.operational
    @test b2.confusion == b.confusion
end

@testset "write_run_record round-trip" begin
    b  = evaluate_model(model, ps, st, rows, store, :dev; device = cpu_device(), batch_size = 4)
    d  = mktempdir()
    rd = joinpath(d, "A_seed11")
    prov = (cell = :A, seed = 11, total_steps = 13069,
            harness_sha = "abc123", manifest_pin = "20260621T120557Z")
    paths = write_run_record(rd, b, prov)
    @test isfile(paths.scores) && isfile(paths.metrics)

    sc = readlines(paths.scores)
    @test sc[1] == "serial_id,score,label"
    @test length(sc) == b.n + 1                            # header + one row per dev scene

    mx = readlines(paths.metrics)
    @test startswith(mx[1], "cell,seed,split")
    @test startswith(mx[2], "A,11,dev,13069")

    # shared metrics.csv is append-only: a second run adds a row, keeps one header
    write_run_record(joinpath(d, "C_seed11"), b,
                     (cell = :C, seed = 11, total_steps = 13069,
                      harness_sha = "abc123", manifest_pin = "x"))
    @test length(readlines(paths.metrics)) == 3
end
