# test_pin_deploy.jl - the selection logic underneath the deploy pin. The real scores come
# from the committed gem runs; this pins the recall-floor operating-point read and the
# median-by-precision pick, so a flipped recall/precision, a threshold off the score grid,
# or a non-reproducible median is caught before the pin is trusted.

using Test
include(joinpath(@__DIR__, "pin_deploy.jl"))

@testset "seed_op" begin
    # separable, floor 0.80: best precision is 1.0 at recall >= floor, threshold on a real score
    op = seed_op([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    @test isapprox(op.precision, 1.0; atol = 1e-12)
    @test op.recall >= HFLOOR - 1e-12
    @test op.threshold in [0.9, 0.8, 0.2, 0.1]
end

@testset "median_index" begin
    # five distinct precisions -> the middle one, independent of input order
    rows = [(seed = 11, precision = 0.92, recall = 0.81, threshold = 0.7),
            (seed = 23, precision = 0.90, recall = 0.82, threshold = 0.6),
            (seed = 41, precision = 0.95, recall = 0.80, threshold = 0.8),
            (seed = 59, precision = 0.91, recall = 0.83, threshold = 0.5),
            (seed = 83, precision = 0.93, recall = 0.80, threshold = 0.75)]
    @test rows[median_index(rows)].seed == 11   # 0.90,0.91,[0.92],0.93,0.95

    # a precision tie is broken by seed id, deterministically
    tied = [(seed = 41, precision = 0.90, recall = 0.8, threshold = 0.5),
            (seed = 11, precision = 0.90, recall = 0.8, threshold = 0.5),
            (seed = 83, precision = 0.92, recall = 0.8, threshold = 0.5),
            (seed = 23, precision = 0.90, recall = 0.8, threshold = 0.5),
            (seed = 59, precision = 0.95, recall = 0.8, threshold = 0.5)]
    # ascending (precision, seed): (.90,11),(.90,23),(.90,41),(.92,83),(.95,59) -> middle seed 41
    @test tied[median_index(tied)].seed == 41
end
