# Gating test for run_ladder.jl's plan_runs (A5, iws-11). CPU-only, no GPU — plan_runs
# reads only a metrics.csv in a directory, so the test drives it against temp dirs.
# The resume gate is the one piece of the driver with real logic; the
# model_fn -> train -> score path it calls is gated already in test_train.jl (A3),
# test_models.jl (A4) and test_eval.jl, and the A5 mem_probe ran a real step on every
# rung.
#
#   julia --project=<harness> experiments/2026-07_architecture/scripts/test_run_ladder.jl

using Test

include(joinpath(@__DIR__, "run_ladder.jl"))   # plan_runs, RUNGS, SEEDS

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

@testset "empty dir: all fifteen, rung-major, dilated first" begin
    plan = plan_runs(mktempdir())
    @test length(plan) == 15
    @test plan[1] == ("dilated", 11)         # first rung, first seed — the canary
    @test plan[2] == ("dilated", 23)         # seeds advance within a rung ...
    @test plan[6] == ("width", 11)           #   ... before the rung advances
    @test Set(plan) == Set((r, s) for r in RUNG_NAMES for s in SEEDS)
end

@testset "recorded rungs are skipped" begin
    d = mktempdir()
    write_metrics(d, [metrics_row("dilated", 11), metrics_row("dilated", 23)])
    plan = plan_runs(d)
    @test length(plan) == 13
    @test ("dilated", 11) ∉ plan
    @test ("dilated", 23) ∉ plan
    @test ("dilated", 41) ∈ plan
    @test ("width", 11) ∈ plan
end

@testset "torn and non-dev rows do not mark a run done" begin
    d = mktempdir()
    write_metrics(d, [metrics_row("dilated", 11),                      # complete -> done
                      join(["width", "11", "dev", "0", "0"], ","),     # torn (5 fields) -> ignored
                      metrics_row("stride1", 11; split = "lockbox")])  # not dev -> ignored
    plan = plan_runs(d)
    @test ("dilated", 11) ∉ plan
    @test ("width", 11) ∈ plan               # the torn line left it pending
    @test ("stride1", 11) ∈ plan             # a lockbox row never marks the dev run done
end

@testset "rungs and seeds are injectable" begin
    plan = plan_runs(mktempdir(); rungs = ["width", "stride1"], seeds = [11, 23])
    @test plan == [("width", 11), ("width", 23), ("stride1", 11), ("stride1", 23)]
end
