#!/usr/bin/env julia
# CPU gating test for summarise_runs.jl. Exercises the preflight, the (cell, seed) lookup,
# the seed-combination arithmetic, the t-stat, the assembled tables and a figure smoke on
# synthetic data — no real metrics, no GPU. Run under the analysis env.
#
#   julia --project=<analysis> test_summarise_runs.jl

using Test, DataFrames, Statistics, HypothesisTests
include(joinpath(@__DIR__, "summarise_runs.jl"))

# A well-formed synthetic metrics table: every (cell, seed), recall on the floor, constant
# provenance, op precision rigged so the cell separations are exact (D = A + 0.05, etc.)
# with a per-seed wobble that cancels in any same-seed contrast.
function synth(; bad = :none)
    base = Dict(:A => 0.78, :C => 0.80, :D => 0.83, :E => 0.76)
    rows = NamedTuple[]
    for (i, s) in enumerate(SEEDS), c in CELLS
        w = 0.001 * i
        push!(rows, (cell = String(c), seed = s, split = "dev", total_steps = 30000,
                     n = 17300, n_pos = 865, n_neg = 16435,
                     auc = 0.985 + w, ap = 0.87,
                     threshold = 0.5,
                     op_precision = base[c] + w, op_recall = 0.80 + w, op_f1 = 0.80,
                     bal_precision = 0.99, bal_recall = 0.80, bal_f1 = 0.88,
                     tp = 692, fp = 180, tn = 16255, fn = 173,
                     harness_sha = "deadbee", manifest_pin = "PIN"))
    end
    df = DataFrame(rows)
    bad === :seed   && (df = df[df.seed .!= last(SEEDS), :])
    bad === :recall && (df[1, :op_recall] = 0.70)
    bad === :prov   && (df[1, :harness_sha] = "other")
    return df
end

@testset "preflight" begin
    @test preflight(synth()).harness_sha == "deadbee"
    @test_throws AssertionError preflight(synth(bad = :seed))
    @test_throws AssertionError preflight(synth(bad = :recall))
    @test_throws AssertionError preflight(synth(bad = :prov))
end

@testset "lookup and seed_combo" begin
    lk = build_lookup(synth())
    da = seed_combo(lk, (:D => 1, :A => -1), :op_precision)
    @test length(da) == length(SEEDS)
    @test all(isapprox.(da, 0.05))                       # wobble cancels within a seed
    inter = seed_combo(lk, (:A => 1, :C => 1, :D => -1, :E => -1), :op_precision)
    @test all(isapprox.(inter, 0.78 + 0.80 - 0.83 - 0.76))
end

@testset "build_lookup rejects duplicates" begin
    df = synth()
    @test_throws ErrorException build_lookup(vcat(df, df[1:1, :]))
end

@testset "tstat matches the known CI" begin
    st = tstat([1.0, 2, 3, 4, 5])
    @test st.mean ≈ 3
    @test st.lo ≈ 1.0367568385224428 atol = 1e-9
    @test st.hi ≈ 4.963243161477557 atol = 1e-9
end

@testset "tables and figure" begin
    lk = build_lookup(synth())
    cells_df, raw = cell_table(lk)
    @test nrow(cells_df) == length(CELLS) * length(CELL_METRICS)

    contr_df = contrast_table(lk)
    @test nrow(contr_df) == length(CONTRASTS) * length(CONTRAST_METRICS)
    da = only(filter(r -> r.contrast == "variety D-A (balanced)" && r.metric == "op_precision",
                     eachrow(contr_df)))
    @test da.mean ≈ 0.05

    d07_df = d07_table(lk)
    @test nrow(d07_df) == length(CELLS) * 2

    mktempdir() do d
        make_figure(raw, joinpath(d, "fig"))
        @test isfile(joinpath(d, "fig.pdf")) && filesize(joinpath(d, "fig.pdf")) > 0
        @test isfile(joinpath(d, "fig.png")) && filesize(joinpath(d, "fig.png")) > 0
    end
end
