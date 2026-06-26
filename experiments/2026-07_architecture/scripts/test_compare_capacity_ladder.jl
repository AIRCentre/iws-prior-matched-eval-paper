# Gating test for compare_capacity_ladder.jl's statistics (A5b, iws-11, D41). CPU-only.
# tci and verdict are the A5 primitives (also gated in test_compare_ladder.jl); the new
# logic is find_knee over the marginal chain, pinned on synthetic verdict sequences.
#
#   julia --project=<iter2 analysis> experiments/2026-07_architecture/scripts/test_compare_capacity_ladder.jl

using Test

include(joinpath(@__DIR__, "compare_capacity_ladder.jl"))   # tci, verdict, find_knee, SEEDS, TSTAR

@testset "tci: mean and 95% interval over five values" begin
    v = [0.80, 0.82, 0.84, 0.86, 0.88]
    c = tci(v)
    @test c.mean ≈ 0.84
    @test c.se ≈ std(v) / sqrt(5)
    @test c.lo ≈ 0.84 - TSTAR * c.se
    @test c.hi ≈ 0.84 + TSTAR * c.se
end

@testset "tci: refuses anything but five values" begin
    @test_throws ErrorException tci([0.1, 0.2, 0.3])
    @test_throws ErrorException tci([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
end

@testset "verdict: the decision rule on a paired-delta interval" begin
    @test verdict((lo = 0.03, hi = 0.07)) === :promote
    @test verdict((lo = -0.07, hi = -0.03)) === :no_lift
    @test verdict((lo = -0.02, hi = 0.04)) === :tie
    @test verdict((lo = 0.0, hi = 0.0)) === :tie
end

@testset "find_knee: first step that does not clear the margin" begin
    mk(to, v) = (to = to, verdict = v)
    @test find_knee([mk("width", :promote), mk("width3", :promote)]) === nothing
    @test find_knee([mk("width", :promote), mk("width3", :tie), mk("width4", :promote)]) == "width3"
    @test find_knee([mk("width", :no_lift)]) == "width"
    @test find_knee(NamedTuple[]) === nothing
end
