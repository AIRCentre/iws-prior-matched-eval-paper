# test_operating_point.jl - the projection and the dev-sourcing guard underneath the step-6
# operating-point read. project() must apply a handed-in threshold with the harness >= semantics;
# chosen_threshold() must take the threshold from deploy_pin (dev) and reject any drift from the
# committed dev band - it must NEVER derive a threshold from the lockbox. Synthetic fixtures pin
# the logic so a flipped inequality, a fencepost, or a silent drift is caught without a full run.

using Test
include(joinpath(@__DIR__, "operating_point.jl"))

@testset "project applies a handed-in threshold with >= semantics" begin
    # two positives (0.9, 0.4), two negatives (0.6, 0.1). threshold 0.5:
    # tp = {0.9}, fn = {0.4}; fp = {0.6}, tn = {0.1}
    scores = [0.9, 0.4, 0.6, 0.1]
    labels = [1, 1, 0, 0]
    p = project(scores, labels, 0.5)
    @test (p.tp, p.fp, p.tn, p.fn) == (1, 1, 1, 1)
    @test isapprox(p.precision, 0.5)
    @test isapprox(p.recall, 0.5)
    @test isapprox(p.f1, 0.5)
    @test isapprox(p.fpr, 0.5)
end

@testset "a score exactly at threshold is a positive prediction (>=)" begin
    # the harness confusion() predicts positive iff score >= threshold, so 0.5 at thr 0.5 fires
    scores = [0.5, 0.5]
    labels = [1, 0]
    p = project(scores, labels, 0.5)
    @test (p.tp, p.fp, p.tn, p.fn) == (1, 1, 0, 0)
end

@testset "project is monotone in the threshold (tighter -> fewer fp, fewer tp)" begin
    scores = [0.95, 0.85, 0.75, 0.2, 0.1]
    labels = [1, 1, 0, 0, 0]
    lo = project(scores, labels, 0.7)
    hi = project(scores, labels, 0.9)
    @test hi.fp <= lo.fp
    @test hi.tp <= lo.tp
end

@testset "chosen_threshold takes the dev pin and rejects drift" begin
    dev_band = [(recall = 0.70, threshold = 0.99),
                (recall = 0.80, threshold = 0.935449),
                (recall = 0.85, threshold = 0.80)]
    good = (confidence_min = 0.935449, recall_floor = 0.80)
    @test isapprox(chosen_threshold(good, dev_band), 0.935449; atol = 1e-9)
    # a pin whose threshold disagrees with the dev band floor row is drift -> error
    drift = (confidence_min = 0.90, recall_floor = 0.80)
    @test_throws ErrorException chosen_threshold(drift, dev_band)
    # a pin recorded at the wrong floor -> error
    wrongfloor = (confidence_min = 0.935449, recall_floor = 0.70)
    @test_throws ErrorException chosen_threshold(wrongfloor, dev_band)
end
