# test_residual_geography.jl - the nearest-neighbour distance underneath the clustering
# read, and the leave-one-out that exposes single-point leverage. The real sets and the null
# come from committed artefacts; this pins the maths against hand-checked configurations so a
# wrong neighbour, an averaging slip, or a misidentified outlier is caught before a run.

using Test
include(joinpath(@__DIR__, "residual_geography.jl"))

@testset "mean_nn" begin
    @test isnan(mean_nn([0.0], [0.0]))
    # two points: each is the other's nearest, so the mean NN is just their separation
    @test isapprox(mean_nn([0.0, 0.0], [0.0, 1.0]), haversine(0, 0, 0, 1); atol = 1e-9)
    # three collinear: ends nearest the middle; middle nearest the closer end
    d1 = haversine(0, 0, 0, 1); d2 = haversine(0, 1, 0, 3)
    @test isapprox(mean_nn([0.0, 0.0, 0.0], [0.0, 1.0, 3.0]), (d1 + d1 + d2) / 3; atol = 1e-9)
end

@testset "loo identifies the outlier" begin
    # a tight triple plus one far point; dropping the far point should give the smallest
    # remaining mean-NN, so argmin of the LOO vector is that point's index
    lons = [0.0, 0.01, 0.02, 50.0]; lats = [0.0, 0.0, 0.0, 0.0]
    loo = loo_mean_nn(lons, lats)
    @test length(loo) == 4
    @test argmin(loo) == 4
    @test loo[4] < loo[1]
end
