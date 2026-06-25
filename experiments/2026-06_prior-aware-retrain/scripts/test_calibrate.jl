# Gating test for calibrate.jl (S8, iws-1). CPU-only, no data, no GPU. The calibration feeds a
# reported artefact, so the transform and its metrics must hold before Arm B is trusted
# (technical rule 8). Runs under the analysis env (Test is stdlib; Statistics and StableRNGs
# are in the env), the same env the driver uses.
#
#   julia --project=experiments/2026-06_prior-aware-retrain/analysis \
#         experiments/2026-06_prior-aware-retrain/scripts/test_calibrate.jl

using Test, Statistics, StableRNGs

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "calibrate.jl"))

@testset "saerens_adjust identity and closed form" begin
    p = [0.01, 0.2, 0.5, 0.8, 0.99]
    @test saerens_adjust(p, 0.5, 0.5) ≈ p                 # no shift when the priors match
    @test saerens_adjust([0.5], 0.5, 0.05)[1] ≈ 0.05      # a 50/50 call reads at the new prior
    # a = 0.1, b = 1.9: 0.97 -> 0.097 / (0.097 + 0.057)
    @test saerens_adjust([0.97], 0.5, 0.05)[1] ≈ 0.097 / 0.154 atol = 1e-9
    @test_throws ErrorException saerens_adjust(p, 0.0, 0.05)
end

@testset "monotonicity (rank preserved)" begin
    rng = StableRNG(11)
    p = rand(rng, 500)
    q = saerens_adjust(p, 0.5, 0.05)
    @test sortperm(p) == sortperm(q)                      # order untouched -> AUC, precision@recall untouched
    @test issorted(saerens_adjust(sort(p), 0.5, 0.05))
end

@testset "EM fixed point and prior recovery" begin
    rng = StableRNG(23)
    # Arbitrary scores: EM must land on its own fixed point, mean(adjust(p, π_src, phat)) = phat.
    p = clamp.(0.5 .+ 0.2 .* randn(rng, 2000), 1e-4, 1 - 1e-4)
    em = saerens_em(p, 0.5)
    @test em.converged
    @test mean(saerens_adjust(p, 0.5, em.prior)) ≈ em.prior atol = 1e-6

    # Recovery: positives ~ f1=Beta(2,1) so a draw is sqrt(U); negatives ~ f0=Beta(1,2) so
    # 1-sqrt(U). With equal source densities the source posterior at π=0.5 is then the draw
    # itself, so feeding it to EM with π_src=0.5 must recover the true data prior, here 0.05,
    # blind to the labels - the Arm B claim in miniature.
    n = 40_000
    y = rand(rng, n) .< 0.05
    src = [yi ? sqrt(rand(rng)) : 1 - sqrt(rand(rng)) for yi in y]
    em2 = saerens_em(src, 0.5)
    @test em2.converged
    @test em2.prior ≈ 0.05 atol = 0.02
end

@testset "calibration metrics" begin
    rng = StableRNG(41)
    # Perfectly calibrated by construction: label drawn Bernoulli(score).
    s = rand(rng, 50_000)
    y = Int.(rand(rng, 50_000) .< s)
    @test ece(s, y; nbins = 20) < 0.03                    # calibrated -> near-zero ECE
    @test brier(fill(0.5, 4), [0, 1, 0, 1]) ≈ 0.25
    @test brier([1.0, 0.0], [1, 0]) ≈ 0.0                 # perfect predictor
    @test nll([0.9, 0.1], [1, 0]) < nll([0.6, 0.4], [1, 0])
    rb = reliability_bins(s, y; nbins = 10)
    @test length(rb.conf) == 10
    @test sum(rb.count) == length(s)
end
