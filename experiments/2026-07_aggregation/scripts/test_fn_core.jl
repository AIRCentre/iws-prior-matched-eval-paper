# test_fn_core.jl - the primitives underneath the FN-core read: miss-counting, the
# all-seed persistence cut, and the band split partitioning forgone positives into systematic
# and stochastic. The real core sizes come from the committed scores; this pins the logic so a
# flipped inequality, a bad cut or a fencepost is caught without a full run.

using Test
include(joinpath(@__DIR__, "fn_core.jl"))

@testset "miss_counts and persistent_misses" begin
    thr = Dict(s => 0.5 for s in SEEDS)
    # 100 missed all five (every score below thr); 200 missed in four (caught on the first seed);
    # 300 missed in none
    pos = Dict(s => Dict(100 => 0.1,
                         200 => (s == SEEDS[1] ? 0.9 : 0.1),
                         300 => 0.9) for s in SEEDS)
    mc = miss_counts(thr, pos, [100, 200, 300])
    @test mc[100] == 5
    @test mc[200] == 4
    @test mc[300] == 0
    @test persistent_misses(thr, pos, [100, 200, 300]) == [100]
end

@testset "a score exactly at threshold is caught, not missed" begin
    # confusion() predicts positive iff score >= threshold, so equality is a catch
    thr = Dict(s => 0.5 for s in SEEDS)
    pos = Dict(s => Dict(100 => 0.5) for s in SEEDS)
    @test miss_counts(thr, pos, [100])[100] == 0
end

@testset "miss_counts errors on a serial missing from a seed" begin
    thr = Dict(s => 0.5 for s in SEEDS)
    pos = Dict(s => Dict(100 => 0.1, (s == SEEDS[3] ? 999 : 200) => 0.1) for s in SEEDS)
    @test_throws ErrorException miss_counts(thr, pos, [100, 200])
end

@testset "band_split partitions forgone into systematic and stochastic" begin
    serials = [1, 2, 3, 4]
    seed = SEEDS[1]
    # threshold 0.5 at every band recall; 1 and 2 forgone, 3 and 4 caught
    gpos = Dict(seed => Dict(1 => 0.1, 2 => 0.2, 3 => 0.9, 4 => 0.8))
    bandthr = Dict(seed => Dict(r => 0.5 for r in BAND))
    core = [1]            # 1 systematic; 2 stochastic
    gem_pers = [1, 2]
    rows = band_split(serials, gpos, bandthr, seed, core, gem_pers)
    @test length(rows) == length(BAND)
    for row in rows
        @test row.forgone == 2
        @test row.systematic_core == 1
        @test row.stochastic_core == 1
        @test row.systematic_core + row.stochastic_core == row.forgone
        @test row.systematic_gem == 2
    end
end

@testset "band_split_mean averages the per-seed counts" begin
    serials = [1, 2]
    # forgone on seed 1 only (both below); never on the others (both above)
    gpos = Dict(s => Dict(1 => (s == SEEDS[1] ? 0.1 : 0.9),
                          2 => (s == SEEDS[1] ? 0.2 : 0.9)) for s in SEEDS)
    bandthr = Dict(s => Dict(r => 0.5 for r in BAND) for s in SEEDS)
    rows = band_split_mean(serials, gpos, bandthr, [1], [1, 2])
    for row in rows
        @test isapprox(row.forgone, 2 / length(SEEDS); atol = 1e-12)        # 2 forgone on 1 of 5 seeds
        @test isapprox(row.systematic_core, 1 / length(SEEDS); atol = 1e-12)
        @test isapprox(row.stochastic_core, 1 / length(SEEDS); atol = 1e-12)
    end
end
