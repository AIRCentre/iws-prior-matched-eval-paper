# Gating test for run_head_ladder.jl's plan_runs (AH2, iws-12). CPU-only, no GPU -
# plan_runs reads only a metrics.csv in a directory, so the test drives it against temp
# dirs. The resume gate is the one piece of the driver with real logic; the
# model_fn -> train -> score path it calls is gated already in test_train.jl,
# test_models.jl (AH1) and test_eval.jl.
#
#   julia --project=<harness> experiments/2026-07_aggregation/scripts/test_run_head_ladder.jl

using Test

include(joinpath(@__DIR__, "run_head_ladder.jl"))   # plan_runs, RUNGS, SEEDS

# A well-formed metrics.csv row: rung name (the 'cell' column), seed, split, then 19
# fillers to make the 22 columns plan_runs expects. Only the completion key
# (rung, seed, split) is read; the metric values are irrelevant here.
metrics_row(rung, seed; split = "dev") =
    join(vcat([string(rung), string(seed), split], fill("0", 19)), ",")

const HDR = "cell,seed,split,total_steps,n,n_pos,n_neg,auc,ap,threshold," *
            "op_precision,op_recall,op_f1,bal_precision,bal_recall,bal_f1," *
            "tp,fp,tn,fn,harness_sha,manifest_pin"

write_metrics(dir, rows) = open(joinpath(dir, "metrics.csv"), "w") do io
    println(io, HDR)
    for r in rows; println(io, r); end
end

const RUNG_NAMES = first.(RUNGS)

@testset "empty dir: all fifteen, rung-major, attn2 first" begin
    plan = plan_runs(mktempdir())
    @test length(plan) == 15
    @test plan[1] == ("attn2", 11)           # first rung, first seed - the canary
    @test plan[2] == ("attn2", 23)           # seeds advance within a rung ...
    @test plan[6] == ("gem", 11)             #   ... before the rung advances
    @test Set(plan) == Set((r, s) for r in RUNG_NAMES for s in SEEDS)
end

@testset "recorded rungs are skipped" begin
    d = mktempdir()
    write_metrics(d, [metrics_row("attn2", 11), metrics_row("attn2", 23)])
    plan = plan_runs(d)
    @test length(plan) == 13
    @test ("attn2", 11) ∉ plan
    @test ("attn2", 23) ∉ plan
    @test ("attn2", 41) ∈ plan
    @test ("gem", 11) ∈ plan
end

@testset "torn and non-dev rows do not mark a run done" begin
    d = mktempdir()
    write_metrics(d, [metrics_row("attn2", 11),                     # complete -> done
                      join(["gem", "11", "dev", "0", "0"], ","),    # torn (5 fields) -> ignored
                      metrics_row("attn", 11; split = "lockbox")])  # not dev -> ignored
    plan = plan_runs(d)
    @test ("attn2", 11) ∉ plan
    @test ("gem", 11) ∈ plan                 # the torn line left it pending
    @test ("attn", 11) ∈ plan                # a lockbox row never marks the dev run done
end

@testset "rungs and seeds are injectable" begin
    plan = plan_runs(mktempdir(); rungs = ["gem", "attn"], seeds = [11, 23])
    @test plan == [("gem", 11), ("gem", 23), ("attn", 11), ("attn", 23)]
end

@testset "parse_args: --steps override and the explicit-runs-dir guard" begin
    # no --steps -> nothing, the full-budget path
    _, _, _, _, _, steps = parse_args(String[])
    @test steps === nothing

    # --steps with an explicit --runs-dir: override returned, dir honoured
    rd, _, _, _, _, steps = parse_args(["--steps", "300", "--runs-dir", "/tmp/scratch_ah2"])
    @test steps == 300
    @test rd == "/tmp/scratch_ah2"

    # --steps without --runs-dir: refused, it would contaminate the canonical runs dir
    @test_throws ErrorException parse_args(["--steps", "300"])

    # --smoke does not exempt it: the guard is general
    @test_throws ErrorException parse_args(["--smoke", "--steps", "300"])

    # non-positive budget: refused, mirroring assert_runnable
    @test_throws ErrorException parse_args(["--steps", "0", "--runs-dir", "/tmp/scratch_ah2"])
end
