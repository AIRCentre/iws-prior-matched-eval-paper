# test_read_gem_p.jl - the :p walk underneath the reader. The real load (envelope key, the
# five checkpoints) is the script's own runtime concern; this pins that find_p picks out the
# GeM exponent and nothing else in these nets.

using Test
include(joinpath(@__DIR__, "read_gem_p.jl"))

@testset "find_p" begin
    @test find_p((p = [4.9f0],)) == [4.9f0]
    ps = (layer_1 = (weight = rand(2), bias = rand(2)),
          layer_4 = (p = [4.2f0],),
          layer_5 = (weight = rand(2),))
    @test find_p(ps) == [4.2f0]
    @test find_p((a = (b = (c = 1,)),)) === nothing       # no :p anywhere
    @test find_p((scale = [1.0], bias = [0.0])) === nothing  # BatchNorm-like, not GeM
end
