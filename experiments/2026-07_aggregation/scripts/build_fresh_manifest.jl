#!/usr/bin/env julia
# build_fresh_manifest.jl — the out-of-time fresh-holdout test set (iws-14 / D53 / D55).
#
# "Fresh" is a verified image whose LAST verdict activity post-dates the split-lock pin
# (2026-06-21T12:05:57+00) and which is not in the frozen split. That data did not exist,
# or was not yet decided, when the split was frozen, so it cannot have leaked — which is
# the whole point of the read it feeds (a temporal-robustness check on the banked gem head,
# read_fresh_holdout.jl). Membership is the human-verdict rule verbatim from
# build_dataset_manifest.sh (D10): latest verdict per (image_id, user_id), an image is in
# iff unanimously one committed class (all verified_positive -> label 1, or all
# verified_negative -> label 0), excluding cross-class disagreement, any inconclusive/invalid
# touch, and abstention-only images.
#
# The frozen split serials (the anti-join input AND the new_site geometry set) come from the
# committed split_manifest — the single source of truth for split membership, never re-derived
# from the DB. new_site tags a fresh scene whose footprint is disjoint from EVERY split member
# (positives and negatives), interiors-intersect being the 2a leakage predicate
# ST_Intersects AND NOT ST_Touches. Because the anti-join spans the whole split, no lockbox
# scene can enter the fresh set — the lockbox read is never re-touched.
#
# Two-commit posture (D55): commit this generator + its test BEFORE it is run, since the
# manifest defines the test set; the frozen manifest lands in a second commit. The build is
# reproducible from the recorded as-of: a re-run with the same --asof reproduces the set.
#
# Run on the webtop under the aggregation analysis env (needs PGPASSWORD in the environment):
#   cd /config/repos/iws-classifier-lab
#   . ~/.config/secrets.env && export PGPASSWORD="$PG_IWS_PASSWORD"
#   /config/.julia/juliaup/julia-1.10.11+0.x64.linux.gnu/bin/julia \
#     --project=experiments/2026-07_aggregation/analysis \
#     experiments/2026-07_aggregation/scripts/build_fresh_manifest.jl --dry-run
#   ... then without --dry-run to freeze the manifest.

using SHA, Dates, Printf

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
const EXP1 = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")

const SPLIT_MANIFEST = joinpath(EXP1, "manifest", "split_manifest_20260621T120557Z.csv")
const N_FROZEN       = 133_610                 # D17 dataset total = every split member
const PIN            = "2026-06-21T12:05:57+00"  # split-lock as-of; freshness is strictly after this
const PIN_STAMP      = "20260621T120557Z"

const OUT_DIR  = joinpath(EXP3, "results", "fresh_holdout")
const MANIFEST = joinpath(OUT_DIR, "fresh_holdout_manifest.csv")
const SIDECAR  = joinpath(OUT_DIR, "fresh_holdout_pin.json")

const PG = `psql -h $(ENV["PGHOST"]) -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1`

# Feasibility counts from the 2026-07-01 scoping query (D53): 661 fresh positives / 10,789
# negatives. A drift REPORT, not a gate — verdicts keep accruing, so the count grows with the
# as-of; a gross departure flags a logic or connection problem, small growth is expected.
const FEAS_POS = 661
const FEAS_NEG = 10_789
const FEAS_TOL = 0.20

# The manifest contract, shared verbatim with read_fresh_holdout.jl. A mismatch here would
# silently break the read, so the test asserts this tuple against a round-trip.
const FRESH_COLUMNS = ("serial_id", "label", "split", "new_site")

struct FreshRow
    serial_id::Int
    label::Int
    new_site::Bool
end

# The frozen split serials, from the committed manifest (rule 5). We only need the first
# column; the split/hotspot/glue columns are irrelevant to the anti-join. The count guard is
# in main, so this stays a pure parse the test can exercise on a small fixture.
function parse_frozen_serials(path::AbstractString)
    serials = Int[]
    open(path) do io
        header = split(strip(readline(io)), ',')
        first(header) == "serial_id" ||
            error("split manifest header starts $(first(header)), expected serial_id")
        for line in eachline(io)
            isempty(strip(line)) && continue
            push!(serials, parse(Int, first(split(line, ','))))
        end
    end
    return serials
end

# Generate the query. The frozen serials go to a temp file for \copy into a temp table; that
# table is joined to metadata for its footprints (GiST-indexed) so new_site is a spatial
# anti-join, and reused as the serial anti-join set. asof and the pin are interpolated as
# timestamptz literals (no embedded quotes/commas, so this is injection-safe for our own ids).
# Written to a file and run with psql -f, matching build_tilestore.jl — \copy paths do not
# interpolate psql -v cleanly, so Julia bakes them in.
function write_query(sql_path, ids_file, out_csv, asof)
    write(sql_path, """
    BEGIN;

    CREATE TEMP TABLE frozen(serial_id bigint) ON COMMIT DROP;
    \\copy frozen(serial_id) FROM '$ids_file'

    CREATE TEMP TABLE frozen_geom ON COMMIT DROP AS
      SELECT f.serial_id, m.geom
      FROM frozen f JOIN metadata m ON m.serial_id = f.serial_id;
    CREATE INDEX frozen_gix ON frozen_geom USING gist (geom);
    ANALYZE frozen_geom;

    CREATE TEMP TABLE fresh ON COMMIT DROP AS
    WITH latest AS (
      SELECT DISTINCT ON (image_id, user_id) image_id, verdict, created_at
      FROM verifications
      WHERE created_at <= '$asof'::timestamptz
      ORDER BY image_id, user_id, created_at DESC, id DESC
    ),
    bucketed AS (
      SELECT image_id,
             max(created_at)                       AS last_verdict,
             bool_or(verdict='verified_positive')  AS has_pos,
             bool_or(verdict='verified_negative')  AS has_neg,
             bool_or(verdict='inconclusive')       AS has_inc,
             bool_or(verdict='invalid')            AS has_inv
      FROM latest GROUP BY image_id
    )
    SELECT b.image_id AS serial_id,
           CASE WHEN b.has_pos THEN 1 ELSE 0 END AS label
    FROM bucketed b
    WHERE b.last_verdict > '$PIN'::timestamptz
      AND ( (b.has_pos AND NOT b.has_neg AND NOT b.has_inc AND NOT b.has_inv)
         OR (b.has_neg AND NOT b.has_pos AND NOT b.has_inc AND NOT b.has_inv) )
      AND b.image_id NOT IN (SELECT serial_id FROM frozen);

    -- canary (as 2a): stored footprints among the fresh candidates should be valid
    SELECT count(*) AS invalid_fresh_footprints
    FROM fresh fr JOIN metadata m ON m.serial_id = fr.serial_id
    WHERE NOT ST_IsValid(m.geom);

    \\copy (SELECT fr.serial_id, fr.label, CASE WHEN NOT EXISTS (SELECT 1 FROM frozen_geom g WHERE ST_Intersects(m.geom, g.geom) AND NOT ST_Touches(m.geom, g.geom)) THEN 1 ELSE 0 END AS new_site FROM fresh fr JOIN metadata m ON m.serial_id = fr.serial_id ORDER BY fr.label DESC, fr.serial_id) TO '$out_csv' WITH (FORMAT csv, HEADER true)

    COMMIT;
    """)
    return sql_path
end

# Parse the \copy output (serial_id,label,new_site) into rows. new_site arrives as 1/0.
function parse_query_output(path::AbstractString)
    rows = FreshRow[]
    open(path) do io
        header = Tuple(split(strip(readline(io)), ','))
        header == ("serial_id", "label", "new_site") ||
            error("query output header $header unexpected")
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            push!(rows, FreshRow(parse(Int, strip(f[1])), parse(Int, strip(f[2])),
                                 strip(f[3]) == "1"))
        end
    end
    return rows
end

# Emit the manifest in the contract read_fresh_holdout.jl parses: split is the constant
# :fresh, new_site as 1/0 (the form the read's parse(Bool, ...) round-trips — proven by the
# read's own test). Rows are sorted positives-first then serial_id ascending.
function emit_manifest(rows::Vector{FreshRow}, path::AbstractString)
    ordered = sort(rows; by = r -> (-r.label, r.serial_id))
    open(path, "w") do io
        println(io, join(FRESH_COLUMNS, ','))
        for r in ordered
            @printf(io, "%d,%d,fresh,%d\n", r.serial_id, r.label, r.new_site ? 1 : 0)
        end
    end
    return ordered
end

function emit_sidecar(rows, asof, stamp, manifest_sha, path::AbstractString)
    n_pos = count(r -> r.label == 1, rows)
    n_neg = count(r -> r.label == 0, rows)
    n_new = count(r -> r.new_site, rows)
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"artefact\": \"out-of-time fresh-holdout manifest (iws-14 / D53 / D55)\",")
        println(io, "  \"fresh_asof_utc\": \"$asof\",")
        println(io, "  \"stamp\": \"$stamp\",")
        println(io, "  \"split_lock_pin\": \"$PIN_STAMP\",")
        println(io, "  \"membership_rule\": \"unanimous committed human verdict, last verdict activity strictly after the split-lock pin, serial_id not in the frozen split (D10/D53)\",")
        println(io, "  \"new_site_rule\": \"footprint interiors disjoint from every split member (ST_Intersects AND NOT ST_Touches), option ii (D55)\",")
        println(io, "  \"n_total\": $(length(rows)),")
        println(io, "  \"n_positive\": $n_pos,")
        println(io, "  \"n_negative\": $n_neg,")
        println(io, "  \"n_new_site\": $n_new,")
        println(io, "  \"sha256\": \"$manifest_sha\",")
        println(io, "  \"generator\": \"experiments/2026-07_aggregation/scripts/build_fresh_manifest.jl\",")
        println(io, "  \"columns\": [\"serial_id\",\"label\",\"split\",\"new_site\"],")
        println(io, "  \"notes\": \"label 1 = IW positive, 0 = negative; split constant 'fresh'; consumed by read_fresh_holdout.jl\"")
        println(io, "}")
    end
end

# Drift report against the feasibility scoping counts (D53). Grows with the as-of, so only a
# gross departure warns; never fatal.
function report_feasibility(n_pos, n_neg)
    for (name, got, feas) in (("positives", n_pos, FEAS_POS), ("negatives", n_neg, FEAS_NEG))
        lo = floor(Int, feas * (1 - FEAS_TOL))
        (got < lo) && @warn "fresh $name below the feasibility floor — check the query/connection" got feasibility = feas floor = lo
    end
end

function parse_args(args)
    asof    = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SS+00")
    dryrun  = false
    refresh = false
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--asof"
            asof = args[i + 1]; i += 2
        elseif a == "--dry-run"
            dryrun = true; i += 1
        elseif a == "--refresh"
            refresh = true; i += 1
        else
            error("unknown argument: $a")
        end
    end
    return asof, dryrun, refresh
end

function main()
    asof, dryrun, refresh = parse_args(ARGS)
    stamp = Dates.format(DateTime(asof[1:19], dateformat"yyyy-mm-ddTHH:MM:SS"), dateformat"yyyymmddTHHMMSSZ")
    mkpath(OUT_DIR)
    (isfile(MANIFEST) && !refresh && !dryrun) &&
        error("$MANIFEST exists — refusing to overwrite the frozen manifest (pass --refresh to rebuild)")

    frozen = parse_frozen_serials(SPLIT_MANIFEST)
    length(frozen) == N_FROZEN ||
        error("frozen split has $(length(frozen)) serials, expected $N_FROZEN (D17)")
    frozen_set = Set(frozen)

    tmp = mktempdir()
    ids_file = joinpath(tmp, "frozen_ids.txt")
    sql_path = joinpath(tmp, "fresh_manifest.sql")
    out_csv  = joinpath(tmp, "fresh_query.csv")
    open(ids_file, "w") do io
        for s in frozen
            println(io, s)
        end
    end

    write_query(sql_path, ids_file, out_csv, asof)
    @info "querying the validation DB" asof stamp n_frozen = length(frozen)
    t = @elapsed run(`$PG -f $sql_path`)
    rows = parse_query_output(out_csv)
    isempty(rows) && error("query returned no fresh rows")

    # Cross-check the SQL anti-join against the authoritative committed set (belt and braces):
    # no fresh serial may be a split member, which entails none is a lockbox scene.
    leaked = filter(r -> r.serial_id in frozen_set, rows)
    isempty(leaked) ||
        error("$(length(leaked)) fresh rows are in the frozen split — anti-join failed")
    all(r -> r.label in (0, 1), rows) || error("a fresh row has a label outside {0,1}")

    n_pos = count(r -> r.label == 1, rows)
    n_neg = count(r -> r.label == 0, rows)
    n_new = count(r -> r.new_site, rows)
    report_feasibility(n_pos, n_neg)
    @printf("fresh query: %d rows (%d pos / %d neg), %d new-site  [%.1fs]\n",
            length(rows), n_pos, n_neg, n_new, t)

    if dryrun
        @info "dry-run — manifest NOT written" would_write = MANIFEST
        return
    end

    ordered = emit_manifest(rows, MANIFEST)
    manifest_sha = bytes2hex(sha256(read(MANIFEST)))
    emit_sidecar(ordered, asof, stamp, manifest_sha, SIDECAR)
    @info "froze fresh-holdout manifest" MANIFEST n = length(ordered) sha = manifest_sha
    @printf("wrote %s (%d rows) + %s\n", MANIFEST, length(ordered), SIDECAR)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
