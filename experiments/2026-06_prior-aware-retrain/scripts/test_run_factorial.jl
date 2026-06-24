# Gating test for run_factorial.jl's plan_runs (S7, iws-1). CPU-only, no GPU, no
# DB, no bucket — plan_runs reads only a metrics.csv in a directory, so the test
# drives it against temp dirs. This is the one piece of the driver with real logic:
# the resume gate that decides what still has to run. The training/eval path it calls
# is already gated in test_train.jl / test_eval.jl, and is exercised end-to-end by the
# smoke run before the full launch.
#
#   julia --project=<harness> experiments/2026-06_prior-aware-retrain/scripts/test_run_factorial.jl

using Test

include(joinpath(@__DIR__, "run_factorial.jl"))   # plan_runs, ARMS, SEEDS

# A well-formed metrics.csv row: cell, seed, split, then 19 filler fields to make
# the 22 columns plan_runs expects. The metric values are irrelevant here — only
# the completion key (cell, seed, split) is read.
metrics_row(cell, seed; split = "dev") =
    join(vcat([string(cell), string(seed), split], fill("0", 19)), ",")

const HDR = "cell,seed,split,total_steps,n,n_pos,n_neg,auc,ap,threshold," *
            "op_precision,op_recall,op_f1,bal_precision,bal_recall,bal_f1," *
            "tp,fp,tn,fn,harness_sha,manifest_pin"

write_metrics(dir, rows) = open(joinpath(dir, "metrics.csv"), "w") do io
    println(io, HDR)
    for r in rows; println(io, r); end
end

@testset "empty dir: all twenty, seed-major" begin
    plan = plan_runs(mktempdir())
    @test length(plan) == 20
    @test plan[1] == (:A, 11)            # first cell, first seed
    @test plan[2] == (:C, 11)            # cells cycle within a seed ...
    @test plan[5] == (:A, 23)            #   ... before the seed advances
    @test Set(plan) == Set((c, s) for s in SEEDS for c in keys(ARMS))
end

@testset "recorded cells are skipped" begin
    d = mktempdir()
    write_metrics(d, [metrics_row(:A, 11), metrics_row(:C, 11)])
    plan = plan_runs(d)
    @test length(plan) == 18
    @test (:A, 11) ∉ plan
    @test (:C, 11) ∉ plan
    @test (:D, 11) ∈ plan
    @test (:A, 23) ∈ plan
end

@testset "torn and non-dev rows do not mark a run done" begin
    d = mktempdir()
    write_metrics(d, [metrics_row(:A, 11),                       # complete -> done
                      join(["D", "11", "dev", "0", "0"], ","),   # torn (5 fields) -> ignored
                      metrics_row(:E, 11; split = "lockbox")])   # not a dev row -> ignored
    plan = plan_runs(d)
    @test (:A, 11) ∉ plan
    @test (:D, 11) ∈ plan                # the torn line left it pending
    @test (:E, 11) ∈ plan                # a lockbox row never marks the dev run done
end

@testset "cells and seeds are injectable" begin
    plan = plan_runs(mktempdir(); cells = [:A, :C], seeds = [11, 23])
    @test plan == [(:A, 11), (:C, 11), (:A, 23), (:C, 23)]
end
