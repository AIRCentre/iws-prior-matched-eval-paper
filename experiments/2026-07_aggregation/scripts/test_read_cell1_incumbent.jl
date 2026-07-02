#!/usr/bin/env julia
# Tests for read_cell1_incumbent.jl — the parse contract, coverage accounting, and the metric
# wiring, all on synthetic fixtures with no DB. The metric maths itself (roc_auc, project_metrics)
# is covered by test_metrics/test_eval; here we pin that derive() reaches for them at the right
# threshold and prior, and that the DB-output parsers enforce their contracts.
#
#   /config/.julia/juliaup/julia-1.10.11+0.x64.linux.gnu/bin/julia \
#     --project=experiments/2026-07_aggregation/read_env \
#     experiments/2026-07_aggregation/scripts/test_read_cell1_incumbent.jl

using Test

include(joinpath(@__DIR__, "read_cell1_incumbent.jl"))

# A hand-checkable set. Positives {0.9,0.6,0.3}, negatives {0.7,0.4,0.2,0.1}. At the 0.5 cut:
# tp=2 (0.9,0.6), fn=1 (0.3); fp=1 (0.7), tn=3. So tpr=2/3, fpr=1/4 — the inputs the balanced
# projection rides on.
const SCORES = [0.9, 0.6, 0.3, 0.7, 0.4, 0.2, 0.1]
const LABELS = [1, 1, 1, 0, 0, 0, 0]

function write_lines(dir, name, lines)
    p = joinpath(dir, name)
    open(p, "w") do io
        for l in lines
            println(io, l)
        end
    end
    return p
end

@testset "parse_scored" begin
    tmp = mktempdir()

    good = write_lines(tmp, "good.csv",
        ["serial_id,label,confidence", "101,1,0.900000", "102,0,0.400000", "103,1,0.550000"])
    rows = parse_scored(good)
    @test length(rows) == 3
    @test rows[1] == ScoredRow(101, 1, 0.9)
    @test [r.serial_id for r in rows] == [101, 102, 103]

    @test_throws ErrorException parse_scored(
        write_lines(tmp, "badhdr.csv", ["id,label,confidence", "1,1,0.5"]))
    @test_throws ErrorException parse_scored(
        write_lines(tmp, "badlabel.csv", ["serial_id,label,confidence", "1,2,0.5"]))
    @test_throws ErrorException parse_scored(
        write_lines(tmp, "hiconf.csv", ["serial_id,label,confidence", "1,1,1.5"]))
    @test_throws ErrorException parse_scored(
        write_lines(tmp, "loconf.csv", ["serial_id,label,confidence", "1,0,-0.1"]))
    @test_throws ErrorException parse_scored(
        write_lines(tmp, "dup.csv", ["serial_id,label,confidence", "7,1,0.9", "7,0,0.2"]))
end

@testset "parse_coverage" begin
    tmp = mktempdir()
    good = write_lines(tmp, "cov.csv",
        ["verified_total,verified_pos,verified_neg,covered_total,covered_pos,covered_neg",
         "130000,6800,123200,129000,6790,122210"])
    c = parse_coverage(good)
    @test c.verified_total == 130000
    @test c.covered_pos == 6790
    @test c.verified_total - c.covered_total == 1000   # uncovered accounting

    @test_throws ErrorException parse_coverage(
        write_lines(tmp, "badcov.csv", ["a,b,c,d,e,f", "1,2,3,4,5,6"]))
end

@testset "derive wiring" begin
    d = derive(SCORES, LABELS)

    # threshold applied at 0.5 — the confusion counts prove it
    @test d.threshold == 0.5
    @test d.at.tp == 2 && d.at.fn == 1
    @test d.at.fp == 1 && d.at.tn == 3

    # reuse, not reimplementation: derive must equal a direct call to the shared functions
    @test d.auc == roc_auc(SCORES, LABELS)
    r = _rates(SCORES, LABELS, 0.5)
    bal = project_metrics(r.tpr, r.fpr, 0.5)
    @test d.balanced.precision == bal.precision
    @test d.balanced.recall == bal.recall
    @test d.balanced.f1 == bal.f1

    # recall is the prior-invariant TPR; balanced precision > the natural-pool precision here
    # (the pool is positive-heavy vs π=0.5, so projecting to balance lifts precision)
    @test d.balanced.recall ≈ 2 / 3
    @test isapprox(d.balanced.precision, 0.5 * (2/3) / (0.5 * (2/3) + 0.5 * (1/4)); atol = 1e-12)
end

@testset "emit round-trip" begin
    tmp = mktempdir()
    rows = [ScoredRow(3, 1, 0.9), ScoredRow(1, 0, 0.2), ScoredRow(2, 1, 0.55)]
    p = joinpath(tmp, "scores_cell1.csv")
    emit_scores(rows, p)
    lines = readlines(p)
    @test lines[1] == "serial_id,score,label"          # frozen artefact format (score before label)
    @test lines[2] == "3,0.900000,1"
    @test length(lines) == 4
end
