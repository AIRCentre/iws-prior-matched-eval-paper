# test_confuser_read.jl - the fire-counting underneath the read. The real-data shape
# (which serials, which thresholds) is fixed by the frozen set and the committed metrics;
# this pins the per-seed threshold comparison and the mean, so a flipped inequality or a
# fencepost is caught without a full run.

using Test
include(joinpath(@__DIR__, "confuser_read.jl"))

@testset "per_serial fire counting" begin
    thr = Dict(s => 0.5 for s in SEEDS)
    s10 = [0.9, 0.9, 0.4, 0.4, 0.9]               # fires on the three >= 0.5 seeds
    s20 = fill(0.1, length(SEEDS))                # never fires
    scores = Dict(SEEDS[i] => Dict(10 => s10[i], 20 => s20[i]) for i in eachindex(SEEDS))
    ps = per_serial([10, 20], thr, scores)
    @test ps[10].fires == 3
    @test isapprox(ps[10].mean, 0.7; atol = 1e-12)
    @test ps[20].fires == 0
    @test isapprox(ps[20].mean, 0.1; atol = 1e-12)
end

@testset "threshold is per-seed and inclusive" begin
    thr = Dict(11 => 0.3, 23 => 0.6, 41 => 0.6, 59 => 0.6, 83 => 0.6)
    scores = Dict(s => Dict(7 => 0.5) for s in SEEDS)   # 0.5 clears only seed 11's 0.3
    @test per_serial([7], thr, scores)[7].fires == 1
    thr2 = Dict(s => 0.5 for s in SEEDS)                # 0.5 >= 0.5 fires everywhere
    @test per_serial([7], thr2, scores)[7].fires == 5
end

@testset "missing serial errors" begin
    thr = Dict(s => 0.5 for s in SEEDS)
    scores = Dict(s => Dict(10 => 0.5) for s in SEEDS)
    @test_throws ErrorException per_serial([10, 99], thr, scores)
end
