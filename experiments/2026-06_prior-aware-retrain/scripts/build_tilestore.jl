#!/usr/bin/env julia
# build_tilestore.jl — materialise the frozen dataset's pixels once into a flat Float32 mmap
# the runs read by index (S6, iws-1). For every serial_id in the split manifest: resolve
# serial_id -> metadata.s3_file, fetch iws/iws/<s3_file> with mcli, run the verbatim
# N0f8 -> [0,1] preprocess, and write the 256x256 slice. Store order is serial_id ascending;
# a serials sidecar keys the store so slice position never implies identity. The build is
# resumable (a per-slice done byte) and never zero-fills a slice it could not fetch — a failed
# scene is collected and the run exits non-zero, leaving the store unfinalised so a re-run
# picks up only what is missing.
#
#   julia --project=<harness> build_tilestore.jl [--dir DIR] [--manifest CSV] [--ntasks N]
#
# Needs PG creds in the environment (PGPASSWORD) and mcli reachable; both read-only.

using Mmap, SHA, Dates, Printf

const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", "..", ".."))
include(joinpath(ROOT, "src", "model.jl"))       # INPUT_SIZE
include(joinpath(ROOT, "src", "preprocess.jl"))   # preprocess_image
include(joinpath(ROOT, "src", "data.jl"))         # load_manifest, assert_manifest, TILE_DIM

const MCLI = get(ENV, "MCLI", "/usr/local/bin/mcli")
const PG = `psql -h $(ENV["PGHOST"]) -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1`

function parse_args(args)
    dir = "/config/projects/iws-classifier/tilestore"
    manifest = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain",
                        "manifest", "split_manifest_20260621T120557Z.csv")
    ntasks = 24
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--dir"
            dir = args[i + 1]; i += 2
        elseif a == "--manifest"
            manifest = args[i + 1]; i += 2
        elseif a == "--ntasks"
            ntasks = parse(Int, args[i + 1]); i += 2
        else
            error("unknown argument: $a")
        end
    end
    return dir, manifest, ntasks
end

# serial_id -> s3_file via the proven BEGIN/COMMIT temp-table join (a bare \copy against a
# temp table is dropped under transaction pooling; the explicit transaction pins one backend).
function resolve_keys(serials::Vector{Int})
    ids_file = "/tmp/2c_store_ids.txt"
    tsv      = "/tmp/2c_store_resolve.tsv"
    sql      = "/tmp/2c_store_resolve.sql"
    open(ids_file, "w") do io
        for s in serials
            println(io, s)
        end
    end
    write(sql, """
    BEGIN;
    CREATE TEMP TABLE mani(serial_id bigint) ON COMMIT DROP;
    \\copy mani(serial_id) FROM '$ids_file'
    \\copy (SELECT mani.serial_id, m.s3_file FROM mani JOIN metadata m ON m.serial_id = mani.serial_id ORDER BY mani.serial_id) TO '$tsv'
    COMMIT;
    """)
    run(`$PG -q -f $sql`)
    keys = Dict{Int,String}()
    for line in eachline(tsv)
        isempty(line) && continue
        sid, key = split(line, '\t'; limit = 2)
        keys[parse(Int, sid)] = String(key)
    end
    length(keys) == length(serials) ||
        error("resolve returned $(length(keys)) keys for $(length(serials)) serial_ids")
    return keys
end

function open_or_create(path, bytes)
    if !isfile(path) || filesize(path) != bytes
        open(path, "w") do io
            truncate(io, bytes)             # a fresh file is zero-filled: blob = zeros, done = 0x00
        end
    end
    return open(path, "r+")
end

function main()
    dir, manifest_path, ntasks = parse_args(ARGS)
    @assert TILE_DIM == INPUT_SIZE[1] == INPUT_SIZE[2] "TILE_DIM disagrees with INPUT_SIZE"
    mkpath(dir)

    rows = load_manifest(manifest_path)
    assert_manifest(rows)                   # refuse anything but the frozen manifest
    serials = sort!([r.serial_id for r in rows])
    n = length(serials)
    msha = bytes2hex(sha256(read(manifest_path)))
    @info "tile store" dir n ntasks manifest = basename(manifest_path)

    @info "resolving serial_id -> s3_file"
    t_res = @elapsed keys = resolve_keys(serials)
    @info "resolved" n_keys = length(keys) seconds = round(t_res; digits = 1)

    blob_path = joinpath(dir, "tiles.f32")
    ser_path  = joinpath(dir, "tiles.serials.txt")
    done_path = joinpath(dir, "tiles.done")

    # The serials sidecar is the store's identity key: write it once and never let a re-run
    # reuse a store whose order disagrees with the manifest.
    if isfile(ser_path)
        readlines(ser_path) == string.(serials) ||
            error("existing serials sidecar disagrees with the manifest order — refusing $dir")
    else
        open(ser_path, "w") do io
            for s in serials
                println(io, s)
            end
        end
    end

    bio  = open_or_create(blob_path, TILE_DIM * TILE_DIM * n * sizeof(Float32))
    blob = Mmap.mmap(bio, Array{Float32,3}, (TILE_DIM, TILE_DIM, n))
    dio  = open_or_create(done_path, n)
    done = Mmap.mmap(dio, Vector{UInt8}, n)

    todo = [k for k in 1:n if done[k] == 0x00]
    @info "slices" total = n already_done = (n - length(todo)) todo = length(todo)

    failures = Channel{Tuple{Int,String}}(Inf)
    counter  = Threads.Atomic{Int}(0)
    nt = length(todo)
    t0 = time()

    asyncmap(todo; ntasks = ntasks) do k
        sid = serials[k]
        key = keys[sid]
        try
            bytes = read(`$MCLI cat iws/iws/$key`)
            isempty(bytes) && error("empty object")
            t = preprocess_image(bytes)
            (size(t) == (TILE_DIM, TILE_DIM) && all(isfinite, t) &&
             all(x -> 0f0 <= x <= 1f0, t)) || error("bad tile $(size(t))")
            blob[:, :, k] = t
            done[k] = 0x01
        catch e
            put!(failures, (sid, sprint(showerror, e)))
        end
        c = Threads.atomic_add!(counter, 1) + 1
        if c % 2000 == 0 || c == nt
            el = time() - t0
            rate = c / max(el, eps())
            @printf("  %7d/%-7d  %6.1f tiles/s  elapsed %6.1fs  eta %6.1fs\n",
                    c, nt, rate, el, (nt - c) / max(rate, eps()))
        end
        nothing
    end
    close(failures)

    Mmap.sync!(blob); Mmap.sync!(done)
    close(bio); close(dio)

    fails = collect(failures)
    if !isempty(fails)
        @error "build incomplete — $(length(fails)) scenes failed; store NOT finalised"
        for (sid, msg) in first(fails, 20)
            println(stderr, "  serial_id=$sid  $msg")
        end
        exit(1)
    end

    # The header is written only on a complete build, so its presence certifies the store.
    open(joinpath(dir, "tiles.json"), "w") do io
        println(io, """
        {
          "shape": [$TILE_DIM, $TILE_DIM, $n],
          "dtype": "float32",
          "order": "serial_id_ascending",
          "manifest_sha256": "$msha",
          "bucket": "iws/iws",
          "built_utc": "$(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"))"
        }""")
    end
    @info "tile store complete" n seconds = round(time() - t0; digits = 1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
