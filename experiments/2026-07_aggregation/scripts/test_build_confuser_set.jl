# test_build_confuser_set.jl - the geometry underneath the confuser-set builder. The
# real-data invariants (anchors recovered, site B a single pass, core reproduced, anchors
# in core) are the builder's own asserts and fire on the live data; this covers the maths
# they rest on, so a wrong distance or a fencepost is caught without a full run.

using Test
include(joinpath(@__DIR__, "build_confuser_set.jl"))

@testset "haversine" begin
    @test haversine(0, 0, 0, 0) == 0.0
    @test isapprox(haversine(0, 0, 1, 0), 111.19; atol = 0.5)   # 1deg lon at equator
    @test haversine(10, -68, 10.1, -68.1) ≈ haversine(10.1, -68.1, 10, -68)
end

@testset "select_within" begin
    # centre (153.0, -68.5); at this latitude 1deg lon ~ 40.7 km, so 0.02deg ~ 0.8 km
    serials = [1, 2, 3]
    lons = [153.0, 153.02, 154.5]
    lats = [-68.5, -68.5, -68.5]
    @test issetequal(select_within(153.0, -68.5, serials, lons, lats, 5.0), [1, 2])
    @test select_within(153.0, -68.5, serials, lons, lats, 0.5) == [1]
    @test isempty(select_within(0.0, 0.0, serials, lons, lats, 5.0))
end
