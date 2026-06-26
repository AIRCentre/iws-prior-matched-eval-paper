# Gating test for compare_head_ladder.jl's statistics and the new ROC sweep (AH2,
# iws-12). CPU-only. The band, AUC and AP come from src/metrics.jl (gated in
# test_metrics.jl); the logic gated here is the one-sample t interval, the decision-rule
# verdict on a seed-paired delta, and roc_points (the ROC curve metrics.jl does not
# carry).
#
#   julia --project=<iter3 analysis> experiments/2026-07_aggregation/scripts/test_compare_head_ladder.jl

using Test

include(joinpath(@__DIR__, "compare_head_ladder.jl"))   # tci, verdict, roc_points, SEEDS, MARGIN, TSTAR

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

@testset "roc_points: endpoints, monotonicity, a separable case" begin
    # perfectly separable: both positives outscore both negatives, so tpr reaches 1 while
    # fpr is still 0 (the top-left corner), then fpr runs out to 1.
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 1, 0, 0]
    r = roc_points(scores, labels)
    @test r.fpr == [0.0, 0.0, 0.0, 0.5, 1.0]
    @test r.tpr == [0.0, 0.5, 1.0, 1.0, 1.0]
    @test (r.fpr[1], r.tpr[1]) == (0.0, 0.0)
    @test (r.fpr[end], r.tpr[end]) == (1.0, 1.0)
    @test issorted(r.fpr)
    @test issorted(r.tpr)
    @test_throws ErrorException roc_points([0.5, 0.6], [1, 1])   # one class only
end
