# Gating test for compare_ladder.jl's statistics (A5, iws-11). CPU-only. The band and
# AUC come from src/metrics.jl (gated in test_metrics.jl); the new logic here is the
# one-sample t interval over the five seeds and the decision-rule verdict on a
# seed-paired delta, so the test pins those on synthetic vectors.
#
#   julia --project=<iter2 analysis> experiments/2026-07_architecture/scripts/test_compare_ladder.jl

using Test

include(joinpath(@__DIR__, "compare_ladder.jl"))   # tci, verdict, SEEDS, MARGIN, TSTAR

@testset "tci: mean and 95% interval over five values" begin
    v = [0.80, 0.82, 0.84, 0.86, 0.88]
    c = tci(v)
    @test c.mean ≈ 0.84
    @test c.se ≈ std(v) / sqrt(5)
    @test c.lo ≈ 0.84 - TSTAR * c.se
    @test c.hi ≈ 0.84 + TSTAR * c.se
    @test (c.hi - c.mean) ≈ (c.mean - c.lo)        # symmetric about the mean
end

@testset "tci: a constant vector has zero width" begin
    c = tci(fill(0.83, 5))
    @test c.mean ≈ 0.83
    @test c.se < 1e-12
    @test c.lo ≈ 0.83
    @test c.hi ≈ 0.83
end

@testset "tci: refuses anything but five values" begin
    @test_throws ErrorException tci([0.1, 0.2, 0.3])
    @test_throws ErrorException tci([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
end

@testset "verdict: the decision rule on a paired-delta interval" begin
    @test verdict((lo =  0.03, hi = 0.07)) === :promote   # CI clears zero
    @test verdict((lo = -0.07, hi = -0.03)) === :no_lift  # CI below zero
    @test verdict((lo = -0.02, hi = 0.04)) === :tie       # straddles zero
    @test verdict((lo =  0.0,  hi = 0.0))  === :tie        # lo == 0 is not > 0
end
