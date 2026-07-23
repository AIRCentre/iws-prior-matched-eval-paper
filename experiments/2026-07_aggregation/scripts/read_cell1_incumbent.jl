#!/usr/bin/env julia
# read_cell1_incumbent.jl — Table 1 cell (1) for the incumbent 34k net (20260602-01):
# its balanced-test performance, the deliberately-misleading number the paper contrasts
# against the operational-prior cell (2) (iws-14 / D07 / D45).
#
# Cell (1) is a pure DB read — no model, no tile store, no GPU. The incumbent already scored
# the archive, so its confidences sit in `classifications` (model_version = 20260602-01). We
# pull (serial_id, D10-verdict label, stored confidence) over the unanimous verified pool and
# compute the two figures the reporting axis needs: the prior-free full-pool AUC (roc_auc) and
# balanced precision/recall/F1 at the deployed 0.5 cut. "Balanced" is NOT a physical 1:1
# resample — it is the SAME π=0.5 projection the lockbox read uses for gem's cell (1)
# (project_metrics over the prior-invariant TPR/FPR), so the two Table-1 rows are one method,
# not two. roc_auc / _rates / project_metrics are reused verbatim from src, never reimplemented.
#
# Coverage is measured, not assumed: some verified images may post-date the incumbent's
# classification run and carry no 20260602-01 row. The read is over the images it did score,
# with the covered fraction recorded and the verified-pool + unrecoverable-June-training
# membership (D04/D09) caveats carried in the report.
#
# Deterministic and re-derivable (unlike the lockbox — no consent gate): the stored confidences
# do not change, so a re-run at the same --asof reproduces the numbers. The two-commit posture is
# for reproducibility, not a single irreversible peek: generator + test committed first, then the
# frozen artefacts. --dry-run runs the query and prints the figures without freezing; --refresh
# overwrites a frozen read.
#
# Run on the webtop under the read env (resolves the eval.jl reporting chain; needs PGPASSWORD):
#   cd /config/repos/iws-classifier-lab
#   . ~/.config/secrets.env && export PGPASSWORD="$PG_IWS_PASSWORD"
#   /config/.julia/juliaup/julia-1.10.11+0.x64.linux.gnu/bin/julia \
#     --project=experiments/2026-07_aggregation/read_env \
#     experiments/2026-07_aggregation/scripts/read_cell1_incumbent.jl --dry-run
#   ... then without --dry-run to freeze the read.

using SHA, Dates, Printf

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))

include(joinpath(ROOT, "src", "metrics.jl"))   # roc_auc, confusion
include(joinpath(ROOT, "src", "eval.jl"))       # _rates, project_metrics (the shared projection)

const MODEL     = "20260602-01"
const THRESHOLD = 0.5          # the deployed cut (iws-8: label = 1 iff confidence >= 0.5)
const BAL_PRIOR = 0.5          # cell (1) is the balanced projection

const OUT_DIR    = joinpath(EXP3, "results", "cell1")
const SCORES_CSV = joinpath(OUT_DIR, "scores_cell1.csv")
const READ_JSON  = joinpath(OUT_DIR, "cell1_read.json")
const READ_MD    = joinpath(OUT_DIR, "cell1_read.md")

const PG = `psql -h $(ENV["PGHOST"]) -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1`

# Verified-pool feasibility, from GOALS (unanimous, 2026-06-19): ~6,735 pos / ~125,580 neg. A
# drift REPORT, not a gate — the pool grows with the as-of, so only a gross shortfall (a logic or
# connection fault) warns. Coverage is the other guard: the incumbent scored ~1.35M images, so we
# expect near-total coverage of the verified pool and warn if it falls short.
const FEAS_POS      = 6_735
const FEAS_NEG      = 125_580
const FEAS_TOL      = 0.20
const COVERAGE_WARN = 0.95

struct ScoredRow
    serial_id::Int
    label::Int
    score::Float64
end

# One flat top-level field from a machine-written flat JSON — unused here beyond parity with the
# other reads, kept out. (No freeze file to read: cell (1) has no upstream sha to match.)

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

# The verified pool is the D10 rule verbatim from build_dataset_manifest.sh / build_fresh_manifest.jl:
# latest verdict per (image_id, user_id), an image in iff unanimously one committed class. It is
# materialised as a temp table so both \copy statements (coverage, then the scored rows) read the
# same set within one transaction. `scored` is the verified pool INNER-joined to the incumbent's
# confidence; coverage contrasts the two. asof is a timestamptz literal (no embedded quotes/commas)
# so this is injection-safe for our own timestamps, and paths are baked in — \copy does not take -v.
function write_query(sql_path, cov_csv, scores_csv, asof)
    write(sql_path, """
    BEGIN;

    CREATE TEMP TABLE verified ON COMMIT DROP AS
    WITH latest AS (
      SELECT DISTINCT ON (image_id, user_id) image_id, verdict, created_at
      FROM verifications
      WHERE created_at <= '$asof'::timestamptz
      ORDER BY image_id, user_id, created_at DESC, id DESC
    ),
    bucketed AS (
      SELECT image_id,
             bool_or(verdict='verified_positive') AS has_pos,
             bool_or(verdict='verified_negative') AS has_neg,
             bool_or(verdict='inconclusive')      AS has_inc,
             bool_or(verdict='invalid')           AS has_inv
      FROM latest GROUP BY image_id
    )
    SELECT image_id, CASE WHEN has_pos THEN 1 ELSE 0 END AS label
    FROM bucketed
    WHERE (has_pos AND NOT has_neg AND NOT has_inc AND NOT has_inv)
       OR (has_neg AND NOT has_pos AND NOT has_inc AND NOT has_inv);

    CREATE TEMP TABLE scored ON COMMIT DROP AS
    SELECT v.image_id AS serial_id, v.label, c.confidence
    FROM verified v
    JOIN classifications c ON c.image_id = v.image_id AND c.model_version = '$MODEL';

    \\copy (SELECT (SELECT count(*) FROM verified) AS verified_total, (SELECT count(*) FROM verified WHERE label=1) AS verified_pos, (SELECT count(*) FROM verified WHERE label=0) AS verified_neg, (SELECT count(*) FROM scored) AS covered_total, (SELECT count(*) FROM scored WHERE label=1) AS covered_pos, (SELECT count(*) FROM scored WHERE label=0) AS covered_neg) TO '$cov_csv' WITH (FORMAT csv, HEADER true)

    \\copy (SELECT serial_id, label, confidence FROM scored ORDER BY serial_id) TO '$scores_csv' WITH (FORMAT csv, HEADER true)

    COMMIT;
    """)
    return sql_path
end

# The scored rows the metrics read off. Asserts the contract as it parses: header shape, score in
# [0,1], label in {0,1}, and serial_id uniqueness (a duplicate would mean the per-model dedup
# assumption is wrong and the join fanned out — fail loudly rather than double-count).
function parse_scored(path::AbstractString)
    rows = ScoredRow[]
    seen = Set{Int}()
    open(path) do io
        header = Tuple(split(strip(readline(io)), ','))
        header == ("serial_id", "label", "confidence") ||
            error("scored header $header unexpected")
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            sid = parse(Int, strip(f[1]))
            lab = parse(Int, strip(f[2]))
            sc  = parse(Float64, strip(f[3]))
            lab in (0, 1) || error("label $lab outside {0,1} for serial_id $sid")
            (0.0 <= sc <= 1.0) || error("confidence $sc outside [0,1] for serial_id $sid")
            sid in seen && error("serial_id $sid appears twice — classifications fanned out")
            push!(seen, sid)
            push!(rows, ScoredRow(sid, lab, sc))
        end
    end
    return rows
end

struct Coverage
    verified_total::Int
    verified_pos::Int
    verified_neg::Int
    covered_total::Int
    covered_pos::Int
    covered_neg::Int
end

function parse_coverage(path::AbstractString)
    open(path) do io
        header = Tuple(split(strip(readline(io)), ','))
        header == ("verified_total", "verified_pos", "verified_neg",
                   "covered_total", "covered_pos", "covered_neg") ||
            error("coverage header $header unexpected")
        f = split(strip(readline(io)), ',')
        length(f) == 6 || error("coverage row has $(length(f)) fields, expected 6")
        return Coverage((parse(Int, strip(x)) for x in f)...)
    end
end

# Everything reported, off the (scores, labels) vector. AUC is prior-free; the balanced cell is the
# π=0.5 projection of the operating point at THRESHOLD — identical to the lockbox's balanced cell.
function derive(scores, labels; threshold = THRESHOLD)
    auc = roc_auc(scores, labels)
    r   = _rates(scores, labels, threshold)
    bal = project_metrics(r.tpr, r.fpr, BAL_PRIOR)
    return (; auc, at = r, balanced = bal, threshold = float(threshold))
end

function emit_scores(rows::Vector{ScoredRow}, path::AbstractString)
    open(path, "w") do io
        println(io, "serial_id,score,label")
        for r in rows
            @printf(io, "%d,%.6f,%d\n", r.serial_id, r.score, r.label)
        end
    end
end

function emit_report(d, cov::Coverage, n, npos, nneg, asof, read_sha)
    gen = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
    r = d.at; b = d.balanced
    covfrac = cov.verified_total == 0 ? 0.0 : cov.covered_total / cov.verified_total
    open(READ_JSON, "w") do io
        println(io, "{")
        println(io, "  \"generated\": \"$gen\",")
        println(io, "  \"generator\": \"scripts/read_cell1_incumbent.jl\",")
        println(io, "  \"model_version\": \"$MODEL\",")
        println(io, "  \"fresh_asof_utc\": \"$asof\",")
        println(io, "  \"read_env_sha\": \"$read_sha\",")
        println(io, "  \"threshold\": $(d.threshold),")
        println(io, "  \"balanced_prior\": $BAL_PRIOR,")
        println(io, "  \"coverage\": {\"verified_total\": $(cov.verified_total), " *
                    "\"verified_pos\": $(cov.verified_pos), \"verified_neg\": $(cov.verified_neg), " *
                    "\"covered_total\": $(cov.covered_total), \"covered_pos\": $(cov.covered_pos), " *
                    "\"covered_neg\": $(cov.covered_neg), \"covered_frac\": $(round(covfrac, digits = 6))},")
        println(io, "  \"n\": $n, \"n_pos\": $npos, \"n_neg\": $nneg,")
        println(io, "  \"auc\": $(d.auc),")
        println(io, "  \"balanced_at_threshold\": {\"precision\": $(b.precision), " *
                    "\"recall\": $(b.recall), \"f1\": $(b.f1)},")
        println(io, "  \"at_threshold\": {\"precision\": $(r.precision), \"recall\": $(r.recall), " *
                    "\"f1\": $(r.f1), \"tpr\": $(r.tpr), \"fpr\": $(r.fpr), " *
                    "\"tp\": $(r.tp), \"fp\": $(r.fp), \"tn\": $(r.tn), \"fn\": $(r.fn)},")
        println(io, "  \"caveats\": \"balanced projection over the verified pool the incumbent " *
                    "scored ($(round(100covfrac, digits = 1))% coverage); verified-pool composition " *
                    "is review-selected, not the stream; June training membership unrecoverable " *
                    "(D04/D09) — the cautionary (1) number by construction\"")
        println(io, "}")
    end
    open(READ_MD, "w") do io
        println(io, "# Cell (1) — incumbent $MODEL balanced-test (iws-14 / D07)\n")
        println(io, "Generated $gen. As-of `$asof`. Balanced = π=0.5 projection at the 0.5 cut, ")
        println(io, "the same operation as the lockbox's cell (1) for gem.\n")
        println(io, "- Verified pool $(cov.verified_total) ($(cov.verified_pos) pos / $(cov.verified_neg) neg); ")
        println(io, "  scored $n ($npos pos / $nneg neg), coverage $(round(100covfrac, digits = 1))%")
        println(io, "- AUC $(round(d.auc, digits = 4)) (prior-free, full pool)")
        println(io, "- Balanced\\@0.5: precision $(round(b.precision, digits = 4)), " *
                    "recall $(round(b.recall, digits = 4)), F1 $(round(b.f1, digits = 4))")
        println(io, "- Caveats: review-selected verified pool; unrecoverable June training " *
                    "membership (D04/D09); the deliberately-misleading balanced number.")
    end
end

function report_feasibility(npos, nneg, cov::Coverage)
    for (name, got, feas) in (("verified positives", cov.verified_pos, FEAS_POS),
                              ("verified negatives", cov.verified_neg, FEAS_NEG))
        lo = floor(Int, feas * (1 - FEAS_TOL))
        (got < lo) && @warn "$name below the feasibility floor — check the query/connection" got feasibility = feas floor = lo
    end
    covfrac = cov.verified_total == 0 ? 0.0 : cov.covered_total / cov.verified_total
    (covfrac < COVERAGE_WARN) &&
        @warn "incumbent coverage of the verified pool is below expectation" covered_frac = round(covfrac, digits = 4) warn_below = COVERAGE_WARN
    return nothing
end

function main()
    asof, dryrun, refresh = parse_args(ARGS)
    mkpath(OUT_DIR)
    (isfile(SCORES_CSV) && !refresh && !dryrun) &&
        error("$SCORES_CSV exists — refusing to overwrite the frozen read (pass --refresh to rebuild)")

    tmp = mktempdir()
    sql_path   = joinpath(tmp, "cell1.sql")
    cov_csv    = joinpath(tmp, "coverage.csv")
    scores_tmp = joinpath(tmp, "scored.csv")

    write_query(sql_path, cov_csv, scores_tmp, asof)
    @info "querying the validation DB" asof model = MODEL
    t = @elapsed run(`$PG -f $sql_path`)

    cov  = parse_coverage(cov_csv)
    rows = parse_scored(scores_tmp)
    isempty(rows) && error("query returned no scored rows")
    report_feasibility(count(r -> r.label == 1, rows), count(r -> r.label == 0, rows), cov)

    scores = [r.score for r in rows]
    labels = [r.label for r in rows]
    npos = count(==(1), labels); nneg = count(==(0), labels)
    d = derive(scores, labels)

    @printf("cell (1): coverage %d/%d (%.1f%%)  AUC %.4f  balanced\\@0.5 P %.4f R %.4f F1 %.4f  [%.1fs]\n",
            cov.covered_total, cov.verified_total, 100 * cov.covered_total / max(cov.verified_total, 1),
            d.auc, d.balanced.precision, d.balanced.recall, d.balanced.f1, t)

    if dryrun
        @info "dry-run — read NOT frozen" would_write = SCORES_CSV
        return
    end

    read_sha = try readchomp(`git -C $ROOT rev-parse --short HEAD`) catch; "unknown" end
    emit_scores(rows, SCORES_CSV)               # frozen raw first, then derive off it
    emit_report(d, cov, length(labels), npos, nneg, asof, read_sha)
    @info "froze cell (1) read" SCORES_CSV READ_JSON n = length(labels)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
