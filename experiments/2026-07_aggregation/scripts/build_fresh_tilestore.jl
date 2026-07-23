#!/usr/bin/env julia
# build_fresh_tilestore.jl — materialise the fresh-holdout scenes' pixels into a flat Float32 mmap
# the read consumes by index (iws-14 / D53 / D55, stage 3). The out-of-time cell-(2) read
# (read_fresh_holdout.jl) scores the banked gem over verified images whose verdict post-dates the
# split-lock pin; this builds the tile store those scenes are read from. It is the fresh sibling of
# the iteration-1 build_tilestore.jl and writes a byte-identical store layout — the same
# tiles.f32 / tiles.serials.txt / tiles.done / tiles.json, serial_id-ascending — so open_tilestore
# (src/data.jl) opens it unchanged.
#
# The one thing that must not drift is the preprocessing recipe. This runs under the SAME
# iteration-1 harness env that built the split and lockbox stores (Images 0.26.2 /
# ImageTransformations 0.10.2 / FileIO 1.19.0), so preprocess_image yields pixels identical in
# recipe to the scored data and the read measures temporal robustness, not a preprocessing delta.
#
# Two deliberate differences from build_tilestore.jl:
#   - it reads the 4-column fresh manifest (serial_id,label,split,new_site), not the 7-column split
#     manifest, so it cannot use load_manifest;
#   - assert_manifest (hard-wired to the frozen split's D17/D24 counts) is replaced by a guard driven
#     off the committed fresh_holdout_pin.json — sha256(manifest) and row count must match the pin —
#     so it refuses to materialise anything but the frozen fresh set.
# resolve_keys and open_or_create are copied verbatim from build_tilestore.jl (small, stable) rather
# than shared, to leave iteration-1's committed builder and its frozen store untouched.
#
# Run on the webtop under the iteration-1 harness env (needs PGPASSWORD in the environment and mcli):
#   cd /config/repos/iws-classifier-lab
#   . ~/.config/secrets.env && export PGPASSWORD="$PG_IWS_PASSWORD"
#   J=/config/.julia/juliaup/julia-1.10.11+0.x64.linux.gnu/bin/julia
#   $J --project=experiments/2026-06_prior-aware-retrain/harness \
#     experiments/2026-07_aggregation/scripts/build_fresh_tilestore.jl --dry-run
#   ... then without --dry-run to materialise the store.

using Mmap, SHA, Dates, Printf

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
include(joinpath(ROOT, "src", "model.jl"))       # INPUT_SIZE
include(joinpath(ROOT, "src", "preprocess.jl"))   # preprocess_image
include(joinpath(ROOT, "src", "data.jl"))         # TILE_DIM, open_tilestore, tile

const MCLI = get(ENV, "MCLI", "/usr/local/bin/mcli")
const PG = `psql -h $(ENV["PGHOST"]) -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1`

const OUT_DIR     = joinpath(EXP3, "results", "fresh_holdout")
const MANIFEST    = joinpath(OUT_DIR, "fresh_holdout_manifest.csv")
const PIN         = joinpath(OUT_DIR, "fresh_holdout_pin.json")
const BUILD_LOG   = joinpath(OUT_DIR, "fresh_tilestore_build.json")   # committed provenance (the store is not)
const FRESH_STORE = "/config/projects/iws-classifier/tilestore_fresh"
const FRESH_COLUMNS = ("serial_id", "label", "split", "new_site")     # shared with read_fresh_holdout.jl

# Lift one flat top-level scalar from a generator-written JSON (mirrors read_fresh_holdout.jl).
# Values never contain spaces, commas or quotes.
function json_field(path, key)
    pat = Regex("\"" * key * "\"\\s*:\\s*\"?([^\",}\\s]+)")
    for line in eachline(path)
        m = match(pat, line)
        m === nothing || return String(m.captures[1])
    end
    error("field $key not found in $path")
end

# The fresh manifest's serial_ids, header-checked against the shared contract so a 7-column split
# manifest or a renamed column is refused here rather than mis-parsed. Only column one is needed to
# materialise pixels; label and new_site belong to the read.
function parse_fresh_serials(path::AbstractString)
    serials = Int[]
    open(path) do io
        header = Tuple(split(strip(readline(io)), ','))
        header == FRESH_COLUMNS ||
            error("fresh manifest header $header != expected $FRESH_COLUMNS")
        for line in eachline(io)
            isempty(strip(line)) && continue
            push!(serials, parse(Int, first(split(line, ','))))
        end
    end
    return serials
end

# Refuse anything but the frozen fresh manifest: the committed pin fixes both the file's sha256 and
# its row count, so a drifted or wrong manifest cannot be materialised. The fresh analogue of
# build_tilestore.jl's assert_manifest, data-driven from the pin rather than baked-in counts.
function assert_frozen_manifest(manifest_path, serials; pin_path = PIN)
    sha = bytes2hex(sha256(read(manifest_path)))
    want = json_field(pin_path, "sha256")
    sha == want || error("fresh manifest sha $sha != pin sha $want — not the frozen manifest")
    n = parse(Int, json_field(pin_path, "n_total"))
    length(serials) == n || error("fresh manifest has $(length(serials)) rows, pin says $n")
    return sha
end

# serial_id -> s3_file via the proven BEGIN/COMMIT temp-table join (mirrors build_tilestore.jl —
# a bare \copy against a temp table is dropped under transaction pooling; the explicit transaction
# pins one backend).
function resolve_keys(serials::Vector{Int})
    tmp      = mktempdir()
    ids_file = joinpath(tmp, "fresh_store_ids.txt")
    tsv      = joinpath(tmp, "fresh_store_resolve.tsv")
    sql      = joinpath(tmp, "fresh_store_resolve.sql")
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

# mirrors build_tilestore.jl: a fresh file is zero-filled (blob = zeros, done = 0x00).
function open_or_create(path, bytes)
    if !isfile(path) || filesize(path) != bytes
        open(path, "w") do io
            truncate(io, bytes)
        end
    end
    return open(path, "r+")
end

# The serials sidecar is the store's identity key. Write it once; a re-run against a store whose
# sidecar disagrees with this manifest's order refuses (the overwrite guard — a same-manifest re-run
# resumes off the done map, a different manifest cannot reuse the directory).
function assert_or_write_sidecar(ser_path, serials)
    if isfile(ser_path)
        readlines(ser_path) == string.(serials) ||
            error("existing serials sidecar disagrees with the manifest order — refusing store dir")
    else
        open(ser_path, "w") do io
            for s in serials
                println(io, s)
            end
        end
    end
    return ser_path
end

# Fetch one scene and preprocess it verbatim, validating the tile before it is trusted (size,
# finite, range) — the same per-slice guard build_tilestore.jl uses, so a set done-byte always means
# a valid tile and never a zero-fill.
function fetch_tile(key)
    bytes = read(`$MCLI cat iws/iws/$key`)
    isempty(bytes) && error("empty object")
    t = preprocess_image(bytes)
    (size(t) == (TILE_DIM, TILE_DIM) && all(isfinite, t) &&
     all(x -> 0f0 <= x <= 1f0, t)) || error("bad tile $(size(t))")
    return t
end

function parse_args(args)
    dir      = FRESH_STORE
    manifest = MANIFEST
    ntasks   = 24
    dryrun   = false
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--dir"
            dir = args[i + 1]; i += 2
        elseif a == "--manifest"
            manifest = args[i + 1]; i += 2
        elseif a == "--ntasks"
            ntasks = parse(Int, args[i + 1]); i += 2
        elseif a == "--dry-run"
            dryrun = true; i += 1
        else
            error("unknown argument: $a")
        end
    end
    return dir, manifest, ntasks, dryrun
end

# Committed provenance for an uncommitted store: ties the on-box pixels back to the committed
# manifest sha and names the recipe env, so the paper's backmatter can reproduce the store.
function emit_build_log(path, dir, n, msha, tile_dim)
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"artefact\": \"fresh-holdout tile store provenance (iws-14 / D55 stage 3)\",")
        println(io, "  \"store_dir\": \"$dir\",")
        println(io, "  \"n\": $n,")
        println(io, "  \"shape\": [$tile_dim, $tile_dim, $n],")
        println(io, "  \"dtype\": \"float32\",")
        println(io, "  \"order\": \"serial_id_ascending\",")
        println(io, "  \"bucket\": \"iws/iws\",")
        println(io, "  \"manifest_sha256\": \"$msha\",")
        println(io, "  \"build_env\": \"experiments/2026-06_prior-aware-retrain/harness (Images 0.26.2, ImageTransformations 0.10.2, FileIO 1.19.0)\",")
        println(io, "  \"julia_version\": \"$(VERSION)\",")
        println(io, "  \"built_utc\": \"$(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"))\",")
        println(io, "  \"generator\": \"experiments/2026-07_aggregation/scripts/build_fresh_tilestore.jl\",")
        println(io, "  \"note\": \"the store itself is an uncommitted box artefact; this file is its committed provenance record\"")
        println(io, "}")
    end
end

function main()
    dir, manifest_path, ntasks, dryrun = parse_args(ARGS)
    @assert TILE_DIM == INPUT_SIZE[1] == INPUT_SIZE[2] "TILE_DIM disagrees with INPUT_SIZE"

    serials_raw = parse_fresh_serials(manifest_path)
    msha = assert_frozen_manifest(manifest_path, serials_raw)
    serials = sort!(copy(serials_raw))
    allunique(serials) || error("fresh manifest has duplicate serial_ids")
    n = length(serials)
    @info "fresh tile store" dir n ntasks manifest = basename(manifest_path) manifest_sha = msha

    @info "resolving serial_id -> s3_file"
    t_res = @elapsed keys = resolve_keys(serials)
    @info "resolved" n_keys = length(keys) seconds = round(t_res; digits = 1)

    if dryrun
        probe = serials[1:min(8, n)]
        for s in probe
            fetch_tile(keys[s])       # errors loudly if a probe scene cannot be fetched or validated
        end
        @info "dry-run OK — store NOT written" probed = length(probe) would_materialise = n dir
        return
    end

    mkpath(dir)
    blob_path = joinpath(dir, "tiles.f32")
    ser_path  = joinpath(dir, "tiles.serials.txt")
    done_path = joinpath(dir, "tiles.done")

    assert_or_write_sidecar(ser_path, serials)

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
        try
            blob[:, :, k] = fetch_tile(keys[sid])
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

    fails = collect(failures)
    if !isempty(fails)
        @error "build incomplete — $(length(fails)) scenes failed; store NOT finalised"
        for (sid, msg) in first(fails, 20)
            println(stderr, "  serial_id=$sid  $msg")
        end
        exit(1)
    end

    # Belt-and-braces before the store is certified: every slice must carry a set done-byte, so a
    # header can never appear over a zero-filled slice the frozen read would silently score.
    all(==(0x01), done) ||
        error("done map has $(count(!=(0x01), done)) unset slices after a clean pass — refusing to finalise")

    Mmap.sync!(blob); Mmap.sync!(done)
    close(bio); close(dio)

    # The header is written only on a complete build, so its presence certifies the store on the box.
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
    emit_build_log(BUILD_LOG, dir, n, msha, TILE_DIM)
    @info "fresh tile store complete" n seconds = round(time() - t0; digits = 1) build_log = BUILD_LOG
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
