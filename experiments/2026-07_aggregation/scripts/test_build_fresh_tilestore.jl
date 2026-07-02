# test_build_fresh_tilestore.jl — the builder's pure logic on synthetic fixtures only. NEVER
# connects to the DB, runs mcli, or writes the real store: resolve_keys/fetch_tile/main are not
# exercised (they need the box and are covered by the dry-run probe plus the post-build integration
# check against the read). What this catches: a mis-parsed fresh manifest, a manifest that slips the
# frozen-pin guard, a wrongly sized store file, a store whose layout the read's own open_tilestore
# cannot consume, and a store dir silently reused under a disagreeing manifest.

using Test
include(joinpath(@__DIR__, "build_fresh_tilestore.jl"))

# Write a store the way main does — sidecar, a correctly sized blob filled with known tiles, an
# all-done map, a header — so the reader's own open_tilestore can be pointed at it. Returns the tiles
# it wrote, keyed by serial_id, for the round-trip comparison.
function write_synthetic_store(dir, serials)
    mkpath(dir)
    n = length(serials)
    assert_or_write_sidecar(joinpath(dir, "tiles.serials.txt"), serials)
    tiles = Dict(s => rand(Float32, TILE_DIM, TILE_DIM) for s in serials)
    bio = open_or_create(joinpath(dir, "tiles.f32"), TILE_DIM * TILE_DIM * n * sizeof(Float32))
    blob = Mmap.mmap(bio, Array{Float32,3}, (TILE_DIM, TILE_DIM, n))
    for (k, s) in enumerate(serials)
        blob[:, :, k] = tiles[s]
    end
    Mmap.sync!(blob); close(bio)
    write(joinpath(dir, "tiles.done"), fill(0x01, n))
    return tiles
end

@testset "parse_fresh_serials: 4-column contract, rejects the split manifest" begin
    mktemp() do path, io
        write(io, "serial_id,label,split,new_site\n")
        write(io, "300,0,fresh,1\n")
        write(io, "100,1,fresh,0\n")
        write(io, "\n")                       # blank lines tolerated
        close(io)
        @test parse_fresh_serials(path) == [300, 100]   # parse order preserved; main sorts later
    end
    # the 7-column split manifest must be refused, not silently mis-read
    mktemp() do path, io
        write(io, "serial_id,label,split,hotspot_id,is_singleton,glue_group,neg_colocated\n")
        write(io, "36850,1,train,1,false,,\n")
        close(io)
        @test_throws ErrorException parse_fresh_serials(path)
    end
    mktemp() do path, io
        write(io, "serial,label,split,new_site\n1,1,fresh,0\n"); close(io)   # renamed column
        @test_throws ErrorException parse_fresh_serials(path)
    end
end

@testset "assert_frozen_manifest: only the pinned sha and count pass" begin
    mktempdir() do dir
        manifest = joinpath(dir, "m.csv")
        write(manifest, "serial_id,label,split,new_site\n100,1,fresh,0\n200,0,fresh,1\n")
        serials = parse_fresh_serials(manifest)
        sha = bytes2hex(sha256(read(manifest)))

        good = joinpath(dir, "pin_good.json")
        write(good, "{\n  \"n_total\": 2,\n  \"sha256\": \"$sha\"\n}\n")
        @test assert_frozen_manifest(manifest, serials; pin_path = good) == sha

        badsha = joinpath(dir, "pin_badsha.json")
        write(badsha, "{\n  \"n_total\": 2,\n  \"sha256\": \"deadbeef\"\n}\n")
        @test_throws ErrorException assert_frozen_manifest(manifest, serials; pin_path = badsha)

        badn = joinpath(dir, "pin_badn.json")
        write(badn, "{\n  \"n_total\": 99,\n  \"sha256\": \"$sha\"\n}\n")
        @test_throws ErrorException assert_frozen_manifest(manifest, serials; pin_path = badn)
    end
end

@testset "open_or_create: sizes correctly and is idempotent" begin
    mktempdir() do dir
        p = joinpath(dir, "blob")
        io = open_or_create(p, 4096); close(io)
        @test filesize(p) == 4096

        # a right-sized existing file is reused r+ without truncation, so content survives
        open(p, "r+") do h; write(h, UInt8[0xAB]); end
        io = open_or_create(p, 4096); close(io)
        @test filesize(p) == 4096
        @test read(p)[1] == 0xAB

        # a wrong-sized file is recreated at the requested size
        io = open_or_create(p, 8192); close(io)
        @test filesize(p) == 8192
    end
end

@testset "assert_or_write_sidecar: writes once, then guards the order" begin
    mktempdir() do dir
        ser = joinpath(dir, "tiles.serials.txt")
        assert_or_write_sidecar(ser, [100, 200, 300])
        @test readlines(ser) == ["100", "200", "300"]
        @test assert_or_write_sidecar(ser, [100, 200, 300]) == ser        # matching re-run is fine
        @test_throws ErrorException assert_or_write_sidecar(ser, [300, 200, 100])  # disagreeing order refused
    end
end

@testset "the store round-trips through the read's own open_tilestore" begin
    mktempdir() do dir
        serials = [100, 200, 300]
        tiles = write_synthetic_store(dir, serials)
        store = open_tilestore(dir)
        @test store.serials == serials
        for s in serials
            @test tile(store, s) == tiles[s]        # pixels identical off the mmap
        end
    end
end

@testset "open_tilestore refuses a corrupt store — the read's safety net" begin
    # a blob shorter than the sidecar implies (a half-built store) must not open
    mktempdir() do dir
        assert_or_write_sidecar(joinpath(dir, "tiles.serials.txt"), [1, 2, 3])
        io = open_or_create(joinpath(dir, "tiles.f32"), TILE_DIM * TILE_DIM * 2 * sizeof(Float32))
        close(io)
        @test_throws ErrorException open_tilestore(dir)
    end
    # duplicate serials in the sidecar must not open
    mktempdir() do dir
        write(joinpath(dir, "tiles.serials.txt"), "100\n100\n")
        io = open_or_create(joinpath(dir, "tiles.f32"), TILE_DIM * TILE_DIM * 2 * sizeof(Float32))
        close(io)
        @test_throws ErrorException open_tilestore(dir)
    end
end
