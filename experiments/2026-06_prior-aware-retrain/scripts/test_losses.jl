# Gating test for losses.jl (S6, iws-1). The load-bearing check is that the class-weighted BCE
# actually realises each cell's configured effective prior (D26) — a miswired weight would
# silently confound the whole factorial. Pinned two ways: the closed-form population minimiser,
# and a gradient fit run through the real weighted_bce so the implementation, not just the
# formula, is exercised. CPU-only, no DB, no bucket. The 4466/81104 counts are D24's realised
# train split.
#
#   julia --project=<harness> test_losses.jl

using Test, Zygote

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "losses.jl"))

sigmoidf(b) = 1f0 / (1f0 + exp(-b))

@testset "class_weights" begin
    @test class_weights(0.5) == (w_pos = 1.0, w_neg = 1.0)          # balanced → plain BCE
    let w = class_weights(0.05)
        @test w.w_pos ≈ 0.10
        @test w.w_neg ≈ 1.90
        @test w.w_pos / w.w_neg ≈ 0.05 / 0.95                       # weight ratio = π/(1-π)
    end
    for π in (0.05, 0.2, 0.5, 0.8)
        w = class_weights(π)
        @test 0.5 * w.w_pos + 0.5 * w.w_neg ≈ 1.0                   # mean weight 1 on a 50/50 batch
    end
end

@testset "effective_prior" begin
    @test effective_prior(:balanced, 4466, 81104) == 0.5
    op = effective_prior(:operational, 4466, 81104)
    @test op ≈ 4466 / 85570
    @test 0.05 < op < 0.055                                          # ~1:18, not the 0.05 scoring prior
    @test_throws ErrorException effective_prior(:bogus, 1, 1)
end

@testset "weight realises the prior — closed form" begin
    for π in (0.05, effective_prior(:operational, 4466, 81104), 0.2, 0.5, 0.8)
        w = class_weights(π)
        @test w.w_pos / (w.w_pos + w.w_neg) ≈ π                      # argmin of the 50/50 population loss
    end
end

@testset "weight realises the prior — gradient fit through weighted_bce" begin
    y = vcat(ones(Float32, 64), zeros(Float32, 64))                 # the fixed 1:1 batch
    fit(π; steps = 5000, lr = 0.5f0) = begin
        w = class_weights(π)
        b = 0.0f0
        for _ in 1:steps
            g = only(Zygote.gradient(bb -> weighted_bce(fill(sigmoidf(bb), 128), y;
                                                         w_pos = w.w_pos, w_neg = w.w_neg), b))
            b -= lr * g
        end
        return sigmoidf(b)
    end
    @test isapprox(fit(0.5), 0.5; atol = 1f-3)
    op = effective_prior(:operational, 4466, 81104)
    @test isapprox(fit(op), Float32(op); atol = 2f-3)
    @test isapprox(fit(0.2), 0.2; atol = 1f-3)
end

@testset "clamp keeps the loss finite at the extremes" begin
    y = Float32[1, 0]
    @test isfinite(weighted_bce(Float32[1, 0], y; w_pos = 1, w_neg = 1))   # exactly-right 0/1 preds
    @test isfinite(weighted_bce(Float32[0, 1], y; w_pos = 1, w_neg = 1))   # maximally wrong
end
