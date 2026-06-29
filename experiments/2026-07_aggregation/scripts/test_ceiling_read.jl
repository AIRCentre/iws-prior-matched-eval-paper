# test_ceiling_read.jl - the logic underneath the ceiling read: fire-counting and floor
# nesting, the exact re-swept ceiling for a known set, and that reaches_095 flips the right way
# at the extremes. The real floor sizes come from the committed gem scores; this pins the
# primitives so a flipped inequality, a bad argmax or a fencepost is caught without a full run.

using Test
include(joinpath(@__DIR__, "ceiling_read.jl"))

@testset "fire_counts and floor_set nesting" begin
    thr = Dict(s => 0.5 for s in SEEDS)
    # neg 10 fires 5/5, neg 20 fires 2/5 (only seeds 11, 23), neg 30 never
    neg = Dict(s => Dict(10 => 0.9, 20 => (s in (11, 23) ? 0.8 : 0.1), 30 => 0.1) for s in SEEDS)
    fc = fire_counts(neg, thr)
    @test fc[10] == 5
    @test fc[20] == 2
    @test fc[30] == 0
    @test floor_set(fc, 5) == [10]
    @test floor_set(fc, 2) == [10, 20]
    @test issubset(Set(floor_set(fc, 4)), Set(floor_set(fc, 2)))   # strict floors nest inside loose
end

@testset "fire_counts errors on a serial missing from a seed" begin
    thr = Dict(s => 0.5 for s in SEEDS)
    neg = Dict(s => Dict(10 => 0.9, (s == 41 ? 99 : 20) => 0.9) for s in SEEDS)
    @test_throws ErrorException fire_counts(neg, thr)
end

@testset "ceiling_seed is the exact re-swept curve" begin
    pos = [0.9, 0.8, 0.7, 0.6]            # four positives
    # one floor negative scoring above all of them: at full recall it is the only FP
    r = ceiling_seed(pos, Dict(1 => 0.95), [1])
    @test isapprox(r.max_f1, 2 * 0.8 * 1.0 / 1.8; atol = 1e-9)   # P 4/5, R 1
    @test isapprox(r.rec_at_max_f1, 1.0; atol = 1e-12)
    # empty floor: perfectly separable, F1 reaches 1
    r0 = ceiling_seed(pos, Dict{Int,Float64}(), Int[])
    @test isapprox(r0.max_f1, 1.0; atol = 1e-9)
    @test r0.reaches_095
end

@testset "reaches_095 is false when the floor swamps the positives" begin
    pos = fill(0.6, 10)
    negm = Dict(i => 0.9 for i in 1:200)   # 200 high-scoring floor negatives
    r = ceiling_seed(pos, negm, collect(1:200))
    @test !r.reaches_095
end
