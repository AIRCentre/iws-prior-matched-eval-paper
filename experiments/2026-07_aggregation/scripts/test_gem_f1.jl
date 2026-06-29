# test_gem_f1.jl - the F1 logic underneath the generator. The real scores come from the
# committed gem runs; this pins that the max-F1 dominates the floor operating point and that
# a separable set scores 1, so a flipped recall/precision or a bad argmax is caught.

using Test
include(joinpath(@__DIR__, "gem_f1.jl"))

@testset "seed_f1" begin
    # perfectly separable -> F1 = 1 at the best point and at the recall floor
    r = seed_f1([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    @test isapprox(r.max_f1, 1.0; atol = 1e-12)
    @test isapprox(r.f1_at_floor, 1.0; atol = 1e-12)
    # max over the curve dominates the floor point, and F1 is bounded above by 1
    r2 = seed_f1([0.9, 0.85, 0.6, 0.55, 0.3, 0.1], [1, 0, 1, 0, 1, 0])
    @test r2.max_f1 >= r2.f1_at_floor - 1e-12
    @test r2.max_f1 <= 1.0 + 1e-12
end
