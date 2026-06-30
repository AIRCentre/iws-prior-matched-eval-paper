# test_read_lockbox.jl — the read's own logic, on synthetic fixtures only. NEVER loads the
# deploy bytes, opens the tile store, or touches the :lockbox split: main/score_split/
# load_deploy/dev_forward_probe are not exercised here. The metric primitives are already
# pinned in metrics.jl's own tests; this catches a flipped guard, a bad JSON lift, or a
# mis-wired derivation before the single read is spent.

using Test
include(joinpath(@__DIR__, "read_lockbox.jl"))

@testset "json_field lifts the top-level value, not the nested one" begin
    mktemp() do path, io
        write(io, """
        {
          "model": "results/deploy/model.jld2",
          "sha256": "TOPLEVEL",
          "derived_from": {
            "model": "results/runs/gem_seed23/model.jld2",
            "sha256": "NESTED"
          }
        }
        """)
        close(io)
        @test json_field(path, "sha256") == "TOPLEVEL"
        @test json_field(path, "model") == "results/deploy/model.jld2"
    end
end

@testset "json_field lifts numeric fields" begin
    mktemp() do path, io
        write(io, "{\n  \"chosen_seed\": 23,\n  \"confidence_min\": 0.935449\n}\n")
        close(io)
        @test parse(Int, json_field(path, "chosen_seed")) == 23
        @test parse(Float64, json_field(path, "confidence_min")) == 0.935449
    end
end

@testset "json_field errors on a missing field" begin
    mktemp() do path, io
        write(io, "{\"a\": 1}\n"); close(io)
        @test_throws ErrorException json_field(path, "nope")
    end
end

@testset "assert_consent gates the read" begin
    @test_throws ErrorException assert_consent(String[])
    @test_throws ErrorException assert_consent(["--dry-run"])
    @test assert_consent(["--i-have-consent"]) === nothing
end

@testset "derive honours the handed-in threshold and wires the primitives" begin
    # 0.9 -> TP, 0.7 -> FP, 0.6 -> FN, 0.1 -> TN at the handed-in threshold 0.65
    scores = [0.9, 0.7, 0.6, 0.1]
    labels = [1, 0, 1, 0]
    d = derive(scores, labels, 0.65)
    @test d.at_thr.tp == 1 && d.at_thr.fp == 1 && d.at_thr.fn == 1 && d.at_thr.tn == 1
    @test isapprox(d.at_thr.precision, 0.5; atol = 1e-12)
    @test isapprox(d.at_thr.recall, 0.5; atol = 1e-12)
    # AUC by hand: positives {0.9, 0.6}, negatives {0.7, 0.1}; ordered pairs pos>neg = 3 of 4
    @test isapprox(d.auc, 0.75; atol = 1e-12)
    @test length(d.band) == length((0.70, 0.75, 0.80, 0.85))
    # each band floor returns a point that actually meets the floor
    for (f, p) in d.band
        @test p.recall >= f
    end
end

@testset "derive does not re-pick the operating point on the data" begin
    # the at-threshold rates must track the HANDED-IN threshold, not an internally optimised one
    scores = [0.95, 0.90, 0.20, 0.10]
    labels = [1, 0, 1, 0]
    loose = derive(scores, labels, 0.05)   # everything predicted positive
    tight = derive(scores, labels, 0.92)   # only 0.95 predicted positive
    @test loose.at_thr.tp == 2 && loose.at_thr.fp == 2
    @test tight.at_thr.tp == 1 && tight.at_thr.fp == 0
end
