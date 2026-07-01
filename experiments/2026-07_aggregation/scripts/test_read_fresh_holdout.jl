# test_read_fresh_holdout.jl — the read's own logic, on synthetic fixtures only. NEVER loads the
# deploy bytes, opens the tile store, or scores anything: main/score_split/load_deploy are not
# exercised. The metric primitives are pinned in metrics.jl's own tests; this catches a bad JSON
# lift, a mis-parsed manifest, a projection wired to the wrong prior, or a re-picked operating point.

using Test
include(joinpath(@__DIR__, "read_fresh_holdout.jl"))

@testset "json_field lifts the top-level value, not the nested one" begin
    mktemp() do path, io
        write(io, """
        {
          "model": "results/deploy/model.jld2",
          "sha256": "TOPLEVEL",
          "derived_from": { "model": "results/runs/gem_seed23/model.jld2", "sha256": "NESTED" }
        }
        """)
        close(io)
        @test json_field(path, "sha256") == "TOPLEVEL"
        @test json_field(path, "model") == "results/deploy/model.jld2"
    end
    mktemp() do path, io
        write(io, "{\n  \"chosen_seed\": 23,\n  \"confidence_min\": 0.935449\n}\n"); close(io)
        @test parse(Int, json_field(path, "chosen_seed")) == 23
        @test parse(Float64, json_field(path, "confidence_min")) == 0.935449
    end
end

@testset "load_fresh_manifest parses the 4-col header and rows" begin
    mktemp() do path, io
        write(io, "serial_id,label,split,new_site\n101,1,fresh,1\n202,0,fresh,0\n"); close(io)
        rows = load_fresh_manifest(path)
        @test length(rows) == 2
        @test rows[1].serial_id == 101 && rows[1].label == 1 && rows[1].split === :fresh && rows[1].new_site
        @test rows[2].label == 0 && rows[2].new_site == false
    end
    mktemp() do path, io
        write(io, "serial_id,label,split\n1,1,fresh\n"); close(io)          # wrong header
        @test_throws ErrorException load_fresh_manifest(path)
    end
end

@testset "derive projects to the operational prior from prior-free rates" begin
    # at threshold 0.5: predicted-positive {0.9,0.8,0.7}; pos are {0.9,0.8}, neg {0.7,0.1}
    #   -> tp 2, fp 1, tn 1, fn 0  =>  tpr 1.0, fpr 0.5, realised precision 2/3
    scores = [0.9, 0.8, 0.7, 0.1]
    labels = [1, 1, 0, 0]
    ns     = [true, false, true, false]
    d = derive(scores, labels, ns, 0.5)
    @test d.full.tpr == 1.0
    @test d.full.fpr == 0.5
    @test isapprox(d.full.operational.precision, 0.05 * 1.0 / (0.05 * 1.0 + 0.95 * 0.5); atol = 1e-12)
    @test isapprox(d.full.operational.recall, 1.0; atol = 1e-12)
    @test isapprox(d.full.realised.precision, 2 / 3; atol = 1e-12)   # at the fresh set's own composition
    # the pi band rises with pi at fixed tpr/fpr (PRIOR_BAND is 0.04 < 0.05 < 0.06)
    @test issorted([m.precision for (_, m) in d.full.band])
end

@testset "derive honours the handed-in threshold, never re-picks it" begin
    scores = [0.95, 0.90, 0.20, 0.10]; labels = [1, 0, 1, 0]; ns = [true, true, true, true]
    loose = derive(scores, labels, ns, 0.05)   # everything predicted positive
    tight = derive(scores, labels, ns, 0.92)   # only 0.95 predicted positive
    @test loose.full.at_thr.tp == 2 && loose.full.at_thr.fp == 2
    @test tight.full.at_thr.tp == 1 && tight.full.at_thr.fp == 0
end

@testset "new-site subset is the masked read; single-class subset -> nothing" begin
    scores = [0.9, 0.8, 0.7, 0.1]; labels = [1, 1, 0, 0]
    d_both = derive(scores, labels, [true, true, true, true], 0.5)
    @test d_both.newsite.n == 4 && d_both.newsite.n_pos == 2 && d_both.newsite.n_neg == 2
    d_pos = derive(scores, labels, [true, true, false, false], 0.5)   # subset all positive
    @test d_pos.newsite === nothing
end
