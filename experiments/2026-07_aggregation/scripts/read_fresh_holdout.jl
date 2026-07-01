#!/usr/bin/env julia
# read_fresh_holdout.jl — out-of-time cell-(2) read for the banked gem head (iws-13/iws-14).
# A testmode forward of the NORMALIZED deploy bytes (gem_seed23, results/deploy/model.jld2 — the
# SAME bytes and SAME dev-fixed threshold as the lockbox read, D46/D49) over a FRESH held-out set:
# verified images whose latest verdict post-dates the split-lock pin (2026-06-21T12:05:57Z) and
# which are not in the frozen split. That data did not exist when the split was frozen, so it
# cannot have leaked. This is a temporal-robustness check — an out-of-time cell (2) — NOT cell (3):
# the population is still the verified/review-selected pool, and true cell (3) is the
# post-deployment validator-adjudicated number.
#
# Unlike the lockbox, the fresh set is NOT composed at the operational prior (it is the raw verified
# pool), so precision is not read straight off it. We take the prior-free TPR/FPR at the dev-fixed
# threshold and PROJECT to pi = 0.05 (project_metrics) — the same prior cell (2) is reported at —
# with the realised-prior figure and a small pi band riding along as a sensitivity read against the
# 4-5% operational-rate approximation. A new-site subset (footprint-disjoint from every split
# hotspot, tagged in the manifest) is read separately: the extrapolation-flavoured number, quoted
# only if its positive count powers it.
#
# CPU only; never loads LuxCUDA. --dry-run exercises the apparatus (sha gate, manifest, store, a
# forward on a handful of fresh tiles) and stops before the full read. Scores hit disk BEFORE any
# metric, and a re-run refuses to overwrite the frozen vector unless --refresh.
#
#   julia --project=<read_env> read_fresh_holdout.jl --dry-run
#   julia --project=<read_env> read_fresh_holdout.jl

using JLD2, SHA, Statistics, Dates, Printf, Lux

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
const MANIFEST_PIN = "20260621T120557Z"     # the split-lock pin; freshness is measured against it

include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(EXP3, "models", "candidates.jl"))   # GeMBlock — in scope to reconstruct the Chain
include(joinpath(ROOT, "src", "preprocess.jl"))
include(joinpath(ROOT, "src", "data.jl"))
include(joinpath(ROOT, "src", "metrics.jl"))
include(joinpath(ROOT, "src", "eval.jl"))

const OUT_DIR     = joinpath(EXP3, "results", "fresh_holdout")
const SCORES_CSV  = joinpath(OUT_DIR, "scores_fresh.csv")
const MANIFEST    = joinpath(OUT_DIR, "fresh_holdout_manifest.csv")
const FREEZE      = joinpath(EXP3, "results", "deploy_freeze.json")
const PIN         = joinpath(EXP3, "results", "deploy_pin.json")
const FRESH_STORE = "/config/projects/iws-classifier/tilestore_fresh"
const OP_PRIOR    = 0.05
const PRIOR_BAND  = (0.04, 0.05, 0.06)       # the operational rate is a 4-5% approximation, not a constant

# Lift one flat top-level field from a generator-written JSON. deploy_freeze.json nests a second
# sha256/model under derived_from, so the first match is the top-level value — the deploy artefact,
# not its provenance parent. Values never contain spaces, commas or quotes.
function json_field(path, key)
    pat = Regex("\"" * key * "\"\\s*:\\s*\"?([^\",}\\s]+)")
    for line in eachline(path)
        m = match(pat, line)
        m === nothing || return String(m.captures[1])
    end
    error("field $key not found in $path")
end

# read-bytes == deploy-bytes: the model scored must be the exact normalized artefact that deploys,
# and the same one the lockbox read scored (D46/D49).
function assert_deploy_bytes(model_path)
    expected = json_field(FREEZE, "sha256")
    got = bytes2hex(sha256(read(model_path)))
    got == expected || error("deploy bytes sha mismatch: $model_path is $got, " *
                             "deploy_freeze.json expects $expected")
    return expected
end

function load_deploy(model_path)
    ck = jldopen(model_path, "r")
    model = ck["model"]; ps = ck["ps"]; st = ck["st"]   # CPU-resident; never moved to a device
    close(ck)
    return model, ps, st
end

# The fresh manifest is bespoke to this read — NOT the frozen split manifest, which carries its own
# hard-coded counts. Columns: serial_id, label (from the verdict), split (always :fresh, kept so
# score_split's filter works), new_site (footprint-disjoint from every split hotspot — the
# extrapolation flag, set by the stage-2 builder). Flat, machine-written, header-checked.
const FRESH_COLUMNS = ("serial_id", "label", "split", "new_site")

struct FreshRow
    serial_id::Int
    label::Int
    split::Symbol
    new_site::Bool
end

function load_fresh_manifest(path::AbstractString)
    rows = FreshRow[]
    open(path) do io
        header = split(strip(readline(io)), ',')
        Tuple(header) == FRESH_COLUMNS ||
            error("fresh manifest header $(Tuple(header)) != expected $FRESH_COLUMNS")
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            push!(rows, FreshRow(parse(Int, strip(f[1])), parse(Int, strip(f[2])),
                                 Symbol(strip(f[3])), parse(Bool, strip(f[4]))))
        end
    end
    isempty(rows) && error("fresh manifest $path has no rows")
    return rows
end

# Operational-prior metrics for a scored set at the dev-fixed threshold. The set is not at 5%, so
# precision is PROJECTED from the prior-free TPR/FPR to pi (project_metrics); the realised-prior
# figure (the at-composition precision) rides along, and the pi band shows sensitivity. auc/ap are
# prior-free discrimination summaries over the raw scores.
function read_at(scores, labels, thr)
    r    = _rates(scores, labels, thr)
    op   = project_metrics(r.tpr, r.fpr, OP_PRIOR)
    band = [(π, project_metrics(r.tpr, r.fpr, π)) for π in PRIOR_BAND]
    return (; n = length(labels), n_pos = count(==(1), labels), n_neg = count(==(0), labels),
              auc = roc_auc(scores, labels), ap = average_precision(scores, labels),
              tpr = r.tpr, fpr = r.fpr,
              operational = op,
              realised = (precision = r.precision, recall = r.recall, f1 = r.f1),
              at_thr = r, band = band)
end

# Full-set read plus the new-site subset (masked by the manifest flag). A single-class subset has no
# AUC/precision to quote, so it comes back as nothing rather than a NaN row.
function derive(scores, labels, new_site::AbstractVector{Bool}, dev_thr)
    full = read_at(scores, labels, dev_thr)
    ns_scores = scores[new_site]; ns_labels = labels[new_site]
    newsite = (count(==(1), ns_labels) == 0 || count(==(0), ns_labels) == 0) ? nothing :
              read_at(ns_scores, ns_labels, dev_thr)
    return (; full, newsite)
end

function emit_scores(ids, scores, labels, newsite)
    open(SCORES_CSV, "w") do io
        println(io, "serial_id,score,label,new_site")
        for (s, v, l, ns) in zip(ids, scores, labels, newsite)
            @printf(io, "%d,%.6f,%d,%d\n", s, v, l, ns ? 1 : 0)
        end
    end
end

function emit_report(d, dev_thr, dev_seed, deploy_sha, read_sha)
    gen = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
    f = d.full
    prj(m) = "{\"precision\": $(m.precision), \"recall\": $(m.recall), \"f1\": $(m.f1)}"
    bandstr(b) = join(["\"$(π)\": " * prj(m) for (π, m) in b], ", ")
    open(joinpath(OUT_DIR, "fresh_holdout_read.json"), "w") do io
        println(io, "{")
        println(io, "  \"generated\": \"$gen\",")
        println(io, "  \"generator\": \"scripts/read_fresh_holdout.jl\",")
        println(io, "  \"kind\": \"out_of_time_cell2_temporal_robustness\",")
        println(io, "  \"deploy_sha256\": \"$deploy_sha\",")
        println(io, "  \"read_env_sha\": \"$read_sha\",")
        println(io, "  \"split_lock_pin\": \"$MANIFEST_PIN\",")
        println(io, "  \"dev_seed\": $dev_seed, \"dev_fixed_threshold\": $dev_thr,")
        println(io, "  \"operational_prior\": $OP_PRIOR,")
        println(io, "  \"full\": {")
        println(io, "    \"n\": $(f.n), \"n_pos\": $(f.n_pos), \"n_neg\": $(f.n_neg),")
        println(io, "    \"auc\": $(f.auc), \"ap\": $(f.ap), \"tpr\": $(f.tpr), \"fpr\": $(f.fpr),")
        println(io, "    \"operational_at_prior\": $(prj(f.operational)),")
        println(io, "    \"realised_prior\": $(prj(f.realised)),")
        println(io, "    \"prior_sensitivity\": {$(bandstr(f.band))}")
        println(io, "  },")
        if d.newsite === nothing
            println(io, "  \"new_site\": null")
        else
            n = d.newsite
            println(io, "  \"new_site\": {")
            println(io, "    \"n\": $(n.n), \"n_pos\": $(n.n_pos), \"n_neg\": $(n.n_neg),")
            println(io, "    \"auc\": $(n.auc), \"ap\": $(n.ap),")
            println(io, "    \"operational_at_prior\": $(prj(n.operational)),")
            println(io, "    \"realised_prior\": $(prj(n.realised))")
            println(io, "  }")
        end
        println(io, "}")
    end
    open(joinpath(OUT_DIR, "fresh_holdout_read.md"), "w") do io
        println(io, "# Fresh-holdout read — out-of-time cell (2), gem (seed $dev_seed)\n")
        println(io, "Generated $gen. Deploy bytes `$deploy_sha`. Fresh = latest verdict after the")
        println(io, "split-lock pin `$MANIFEST_PIN`, not in the frozen split. Same bytes and the same")
        println(io, "dev-fixed threshold ($dev_thr) as the lockbox read — a temporal-robustness check,")
        println(io, "not cell (3).\n")
        println(io, "- Full fresh set: n $(f.n) ($(f.n_pos) pos / $(f.n_neg) neg)")
        println(io, "- AUC $(round(f.auc, digits = 4))  AP $(round(f.ap, digits = 4))")
        println(io, "- Operational prior pi=$OP_PRIOR (projected): precision " *
                    "$(round(f.operational.precision, digits = 4)), recall " *
                    "$(round(f.operational.recall, digits = 4)), F1 $(round(f.operational.f1, digits = 4))")
        println(io, "- At realised prior: precision $(round(f.realised.precision, digits = 4)), " *
                    "recall $(round(f.realised.recall, digits = 4))")
        if d.newsite === nothing
            println(io, "- New-site subset: single-class or empty; not reported")
        else
            n = d.newsite
            println(io, "- New-site subset: n $(n.n) ($(n.n_pos) pos / $(n.n_neg) neg); op@pi=$OP_PRIOR " *
                        "precision $(round(n.operational.precision, digits = 4)), recall " *
                        "$(round(n.operational.recall, digits = 4)) — quote only if the positive count powers it")
        end
        println(io, "\nCompare against the lockbox cell (2) at the same operating point " *
                    "(results/lockbox/lockbox_read).")
    end
end

function main()
    args = ARGS
    dryrun  = "--dry-run" in args
    refresh = "--refresh" in args
    mkpath(OUT_DIR)
    (isfile(SCORES_CSV) && !refresh && !dryrun) &&
        error("$SCORES_CSV exists — refusing to overwrite the frozen scores (pass --refresh to re-score)")

    model_path = joinpath(ROOT, json_field(FREEZE, "model"))
    deploy_sha = assert_deploy_bytes(model_path)
    dev_thr  = parse(Float64, json_field(PIN, "confidence_min"))
    dev_seed = parse(Int, json_field(PIN, "chosen_seed"))
    read_sha = try readchomp(`git -C $ROOT rev-parse --short HEAD`) catch; "unknown" end

    rows  = load_fresh_manifest(MANIFEST)
    store = open_tilestore(FRESH_STORE)
    want  = Set(r.serial_id for r in rows)              # the fresh store must hold exactly the fresh set
    have  = Set(store.serials)
    have == want || error("fresh tile store scene set != manifest: " *
                          "$(length(setdiff(want, have))) missing, $(length(setdiff(have, want))) extra")
    model, ps, st = load_deploy(model_path)

    if dryrun
        ids = [r.serial_id for r in rows][1:min(8, length(rows))]
        ŷ, _ = model(gather_batch(store, ids), ps, Lux.testmode(st))
        all(isfinite, vec(ŷ)) || error("fresh forward probe produced a non-finite score")
        @info "dry-run OK — fresh set NOT fully scored" deploy_sha dev_seed dev_thr probe = length(ids) would_score = length(rows)
        return
    end

    @info "reading the fresh holdout" deploy_sha dev_seed dev_thr n = length(rows)
    scores, labels = score_split(model, ps, st, rows, store, :fresh; device = cpu_device(), batch_size = 128)
    ids     = [r.serial_id for r in rows if r.split === :fresh]
    newsite = [r.new_site  for r in rows if r.split === :fresh]
    emit_scores(ids, scores, labels, newsite)          # the frozen artefact, written first
    d = derive(scores, labels, newsite, dev_thr)
    emit_report(d, dev_thr, dev_seed, deploy_sha, read_sha)
    r = d.full.operational
    @printf("fresh read done — n %d (%d pos / %d neg)  AUC %.4f  op@%.2f precision %.4f recall %.4f\n",
            d.full.n, d.full.n_pos, d.full.n_neg, d.full.auc, OP_PRIOR, r.precision, r.recall)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
