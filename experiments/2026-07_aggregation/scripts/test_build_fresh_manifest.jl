# test_build_fresh_manifest.jl — the builder's pure logic on synthetic fixtures only. NEVER
# connects to the DB, runs psql, or writes to results/: write_query/main are not exercised.
# What this catches: a broken frozen-serial parse, a mis-parsed query output, an emitted
# manifest the read cannot consume, a wrong sort, a bad sidecar. The spatial new_site
# predicate and the membership SQL are PostGIS-side and covered by the post-build integration
# check against the real read, not here.

using Test
include(joinpath(@__DIR__, "build_fresh_manifest.jl"))

# A faithful copy of read_fresh_holdout.jl::load_fresh_manifest, so we prove the emitted
# manifest parses under the READ's own contract without dragging the read's env in here. If
# the read changes its parser, this copy — and the real integration check — must move with it.
const READ_FRESH_COLUMNS = ("serial_id", "label", "split", "new_site")
function read_style_load(path)
    rows = NamedTuple[]
    open(path) do io
        header = split(strip(readline(io)), ',')
        Tuple(header) == READ_FRESH_COLUMNS ||
            error("header $(Tuple(header)) != $READ_FRESH_COLUMNS")
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            push!(rows, (serial_id = parse(Int, strip(f[1])), label = parse(Int, strip(f[2])),
                         split = Symbol(strip(f[3])), new_site = parse(Bool, strip(f[4]))))
        end
    end
    return rows
end

@testset "the emit contract matches the read verbatim" begin
    @test FRESH_COLUMNS == READ_FRESH_COLUMNS
end

@testset "parse_frozen_serials reads column one, ignores the rest" begin
    mktemp() do path, io
        write(io, "serial_id,label,split,hotspot_id,is_singleton,glue_group,neg_colocated\n")
        write(io, "36850,1,train,1,false,,\n")
        write(io, "40001,0,lockbox,,,,\n")
        write(io, "\n")                      # blank lines tolerated
        close(io)
        s = parse_frozen_serials(path)
        @test s == [36850, 40001]
    end
    mktemp() do path, io
        write(io, "wrong,label\n1,1\n"); close(io)
        @test_throws ErrorException parse_frozen_serials(path)
    end
end

@testset "parse_query_output maps 1/0 to Bool" begin
    mktemp() do path, io
        write(io, "serial_id,label,new_site\n900001,1,1\n900002,0,0\n"); close(io)
        rows = parse_query_output(path)
        @test length(rows) == 2
        @test rows[1] == FreshRow(900001, 1, true)
        @test rows[2] == FreshRow(900002, 0, false)
    end
    mktemp() do path, io
        write(io, "serial_id,label\n1,1\n"); close(io)   # wrong header
        @test_throws ErrorException parse_query_output(path)
    end
end

@testset "emit_manifest: header, split constant, 1/0, positives-first sort" begin
    rows = [FreshRow(500, 0, true), FreshRow(100, 1, false),
            FreshRow(300, 0, false), FreshRow(200, 1, true)]
    mktemp() do path, _
        ordered = emit_manifest(rows, path)
        # positives before negatives, serial ascending within each class
        @test [r.serial_id for r in ordered] == [100, 200, 300, 500]
        @test [r.label     for r in ordered] == [1, 1, 0, 0]

        lines = readlines(path)
        @test lines[1] == "serial_id,label,split,new_site"
        @test lines[2] == "100,1,fresh,0"
        @test lines[3] == "200,1,fresh,1"
        @test lines[4] == "300,0,fresh,0"
        @test lines[5] == "500,0,fresh,1"

        # the whole point: the read's own parser consumes it, and 1/0 -> Bool round-trips
        back = read_style_load(path)
        @test length(back) == 4
        @test all(r -> r.split === :fresh, back)
        @test [r.serial_id for r in back] == [100, 200, 300, 500]
        @test back[2].new_site == true && back[1].new_site == false
    end
end

@testset "emit_sidecar records the counts" begin
    rows = [FreshRow(1, 1, true), FreshRow(2, 1, false), FreshRow(3, 0, true)]
    mktemp() do path, _
        emit_sidecar(rows, "2026-07-01T18:00:00+00", "20260701T180000Z", "deadbeef", path)
        blob = read(path, String)
        @test occursin("\"n_total\": 3", blob)
        @test occursin("\"n_positive\": 2", blob)
        @test occursin("\"n_negative\": 1", blob)
        @test occursin("\"n_new_site\": 2", blob)
        @test occursin("\"sha256\": \"deadbeef\"", blob)
        @test occursin("\"split_lock_pin\": \"20260621T120557Z\"", blob)
    end
end

@testset "report_feasibility warns low, never throws" begin
    @test report_feasibility(FEAS_POS, FEAS_NEG) === nothing     # on-count: no warn, no throw
    @test report_feasibility(0, 0) === nothing                   # far below floor: warns, still returns
end
