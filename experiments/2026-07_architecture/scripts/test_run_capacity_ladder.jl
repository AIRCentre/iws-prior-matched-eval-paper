# Gating test for run_capacity_ladder.jl's plan_runs (A5b, iws-11, D41). CPU-only,
# no GPU — plan_runs reads only a metrics.csv in a directory, so the test drives it
# against temp dirs. Mirrors test_run_ladder.jl (A5); the rung set is the two width
# capacity rungs, ten runs over the five seeds.
#
#   julia --project=<harness> experiments/2026-07_architecture/scripts/test_run_capacity_ladder.jl

using Test

include(joinpath(@__DIR__, "run_capacity_ladder.jl"))   # plan_runs, RUNGS, SEEDS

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

@testset "empty dir: all ten, rung-major, width3 first" begin
    plan = plan_runs(mktempdir())
    @test length(plan) == 10
    @test plan[1] == ("width3", 11)          # first rung, first seed
    @test plan[2] == ("width3", 23)          # seeds advance within a rung ...
    @test plan[6] == ("width4", 11)          #   ... before the rung advances
    @test Set(plan) == Set((r, s) for r in RUNG_NAMES for s in SEEDS)
end

@testset "recorded rungs are skipped" begin
    d = mktempdir()
    write_metrics(d, [metrics_row("width3", 11), metrics_row("width3", 23)])
    plan = plan_runs(d)
    @test length(plan) == 8
    @test ("width3", 11) ∉ plan
    @test ("width3", 23) ∉ plan
    @test ("width3", 41) ∈ plan
    @test ("width4", 11) ∈ plan
end

@testset "torn and non-dev rows do not mark a run done" begin
    d = mktempdir()
    write_metrics(d, [metrics_row("width3", 11),
                      join(["width4", "11", "dev", "0", "0"], ","),       # torn (5 fields)
                      metrics_row("width4", 11; split = "lockbox")])      # not dev
    plan = plan_runs(d)
    @test ("width3", 11) ∉ plan
    @test ("width4", 11) ∈ plan
end

@testset "rungs and seeds are injectable" begin
    plan = plan_runs(mktempdir(); rungs = ["width3", "width4"], seeds = [11, 23])
    @test plan == [("width3", 11), ("width3", 23), ("width4", 11), ("width4", 23)]
end
