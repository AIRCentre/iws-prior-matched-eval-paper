# Gating test for src/metrics.jl: pin our hand-rolled metrics to values that sklearn
# produces, plus the tie and edge cases that are where a hand-rolled implementation
# goes wrong. No GPU, no data — runs in seconds, and nothing else in the harness is
# trusted until this is green.

using Test

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "metrics.jl"))

@testset "metrics — sklearn-matching fixture" begin
    # sklearn's canonical small case: roc_auc_score 0.75, average_precision_score
    # 0.8333… (= 5/6). Best precision at recall ≥ 0.8 is 2/3, reached at threshold 0.35
    # where recall is 1.0.
    scores = [0.1, 0.4, 0.35, 0.8]
    labels = [0, 0, 1, 1]
    @test roc_auc(scores, labels) ≈ 0.75
    @test average_precision(scores, labels) ≈ 5 / 6
    pr = precision_at_recall(scores, labels; floor = 0.80)
    @test pr.precision ≈ 2 / 3
    @test pr.recall ≈ 1.0
    @test pr.threshold ≈ 0.35
end

@testset "metrics — ties" begin
    # Everything tied: no ranking information, so AUC is 0.5 under mean-rank handling.
    @test roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) ≈ 0.5
    # A tied block straddling the class boundary; sklearn gives 0.75 here too (the
    # positive tied with two negatives contributes half-credit on each pair).
    @test roc_auc([0.3, 0.3, 0.3, 0.9], [0, 0, 1, 1]) ≈ 0.75
end

@testset "metrics — edge cases" begin
    # Perfect separation.
    s = [0.9, 0.8, 0.2, 0.1]; y = [1, 1, 0, 0]
    @test roc_auc(s, y) ≈ 1.0
    @test average_precision(s, y) ≈ 1.0
    @test precision_at_recall(s, y; floor = 0.80).precision ≈ 1.0
    # One class only — AUC and AP are undefined and come back NaN rather than throwing.
    @test isnan(roc_auc([0.2, 0.7, 0.4], [1, 1, 1]))
    @test isnan(average_precision([0.2, 0.7, 0.4], [0, 0, 0]))
    # Confusion counts and F1 at a threshold.
    c = confusion([0.9, 0.6, 0.4, 0.1], [1, 1, 0, 0], 0.5)
    @test (c.tp, c.fp, c.tn, c.fn) == (2, 0, 2, 0)
    @test f1_at([0.9, 0.6, 0.4, 0.1], [1, 1, 0, 0], 0.5) ≈ 1.0
end
