# Gating test for data.jl piece 1: manifest parsing (header validation + a few rows),
# the frozen-counts guard against the real manifest, and cell→pool resolution including
# the :narrow nesting, determinism, and seed-sensitivity that the factorial leans on.
# CPU-only, no DB and no bucket.

using Test

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "data.jl"))

const MANIFEST = normpath(joinpath(@__DIR__, "..", "manifest", "split_manifest_20260621T120557Z.csv"))

@testset "manifest parse — synthetic" begin
    tmp = tempname()
    open(tmp, "w") do io
        println(io, join(MANIFEST_COLUMNS, ","))
        println(io, "100,1,train,1,false,,")
        println(io, "101,1,lockbox,2,true,,")
        println(io, "200,0,dev,3,false,,5")
        println(io, "300,0,train,,,,8")
    end
    rows = load_manifest(tmp)
    @test length(rows) == 4
    @test rows[1].serial_id == 100 && rows[1].label == 1 && rows[1].split === :train
    @test rows[1].is_singleton == false
    @test rows[2].split === :lockbox && rows[2].is_singleton == true
    @test rows[3].label == 0 && rows[3].split === :dev
    @test rows[4].label == 0 && rows[4].is_singleton == false   # blank is_singleton reads false

    # a reordered header must be rejected, not silently mis-parsed
    bad = tempname()
    open(bad, "w") do io
        println(io, "label,serial_id,split,hotspot_id,is_singleton,glue_group,neg_colocated")
        println(io, "1,100,train,1,false,,")
    end
    @test_throws ErrorException load_manifest(bad)
end

@testset "frozen counts (D17/D24)" begin
    @test assert_manifest(load_manifest(MANIFEST))
end

@testset "pool resolution (D26)" begin
    rows = load_manifest(MANIFEST)
    wide   = resolve_pools(rows, (variety = :wide,   ratio = :balanced), 11)
    narrow = resolve_pools(rows, (variety = :narrow, ratio = :balanced), 11)

    @test length(wide.positives) == 4466
    @test length(wide.negatives) == 81104
    @test length(narrow.positives) == 4466
    @test length(narrow.negatives) == 4466                       # sized to train positives
    @test allunique(narrow.negatives)
    @test issubset(Set(narrow.negatives), Set(wide.negatives))   # nested within wide

    # same seed reproduces; a different seed draws differently
    @test resolve_pools(rows, (variety = :narrow, ratio = :balanced), 11).negatives == narrow.negatives
    @test resolve_pools(rows, (variety = :narrow, ratio = :balanced), 23).negatives != narrow.negatives
end
