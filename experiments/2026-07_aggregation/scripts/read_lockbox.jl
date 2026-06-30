#!/usr/bin/env julia
# read_lockbox.jl — the single, consent-gated lockbox read for the banked gem head
# (iws-13 step 5 / AH4 / D32). ONE testmode forward pass of the NORMALIZED deploy bytes
# (gem_seed23, results/deploy/model.jld2 — the bytes that deploy, D46) over the :lockbox
# split, producing the frozen scores_lockbox.csv. The raw scores hit disk BEFORE any metric
# is computed, so the irreversible read survives a later derivation bug. Everything
# reported — the lockbox-internal p@recall-0.80 (the dev>=lockbox ranking check), the
# operational figures at the dev-FIXED threshold (deploy_pin.json confidence_min, handed in,
# never re-chosen on the lockbox — eval.jl's discipline), AUC, AP, the recall-floor band,
# the balanced projection — derives off that one frozen vector, so the model never sees the
# lockbox twice. The step-6 operating point projects onto the same frozen scores later.
#
# Irreversible: spends the single read (D32/D45). Refuses unless --i-have-consent is set,
# the deploy bytes sha matches deploy_freeze.json, and no scores_lockbox.csv already exists.
# CPU only; never loads LuxCUDA, never calls gpu_device. --dry-run runs the whole apparatus
# (sha gate, manifest/store asserts, a forward on a DEV tile) and stops before the lockbox
# is scored.
#
#   julia --project=<read_env> read_lockbox.jl --dry-run
#   julia --project=<read_env> read_lockbox.jl --i-have-consent

using JLD2, SHA, Statistics, Dates, Printf, Lux

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
const EXP1 = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")
const MANIFEST_PIN = "20260621T120557Z"

include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(EXP3, "models", "candidates.jl"))   # GeMBlock — in scope to reconstruct the Chain
include(joinpath(ROOT, "src", "preprocess.jl"))
include(joinpath(ROOT, "src", "data.jl"))
include(joinpath(ROOT, "src", "metrics.jl"))
include(joinpath(ROOT, "src", "eval.jl"))

const OUT_DIR     = joinpath(EXP3, "results", "lockbox")
const SCORES_CSV  = joinpath(OUT_DIR, "scores_lockbox.csv")
const FREEZE      = joinpath(EXP3, "results", "deploy_freeze.json")
const PIN         = joinpath(EXP3, "results", "deploy_pin.json")
const STORE_DIR   = "/config/projects/iws-classifier/tilestore"
const RECALL_BAND = (0.70, 0.75, 0.80, 0.85)

# Lift one flat top-level field out of a generator-written JSON. These files are
# machine-emitted and flat; deploy_freeze.json carries a SECOND "sha256"/"model" nested
# under "derived_from", so the first match is the top-level value — the deploy artefact,
# not its provenance parent. Values here never contain spaces, commas or quotes.
function json_field(path, key)
    pat = Regex("\"" * key * "\"\\s*:\\s*\"?([^\",}\\s]+)")
    for line in eachline(path)
        m = match(pat, line)
        m === nothing || return String(m.captures[1])
    end
    error("field $key not found in $path")
end

# Refuse to score the lockbox without an explicit, in-band consent token. --dry-run is the
# only way to exercise the apparatus without it.
function assert_consent(args)
    ("--i-have-consent" in args) || error(
        "read_lockbox.jl spends the SINGLE lockbox read (D32/D45). Refusing without " *
        "--i-have-consent. Use --dry-run to validate the apparatus without scoring the lockbox.")
    return nothing
end

# read-bytes == deploy-bytes: the model scored must be the exact normalized artefact that
# deploys (D45/D46).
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

# A forward on a handful of DEV scenes — proves model + ps + st + store + the CPU forward
# path end to end with the lockbox untouched. The dry-run's terminal check.
function dev_forward_probe(model, ps, st, rows, store; n = 8)
    ids = [r.serial_id for r in rows if r.split === :dev][1:n]
    x = gather_batch(store, ids)
    ŷ, _ = model(x, ps, Lux.testmode(st))
    all(isfinite, vec(ŷ)) || error("dev forward probe produced a non-finite score")
    return n
end

# Everything reported, derived off the frozen score vector. dev_thr is fixed on dev and
# handed in; the lockbox never chooses its own operating point. Pure over (scores, labels) —
# the unit the test pins.
function derive(scores, labels, dev_thr)
    auc  = roc_auc(scores, labels)
    ap   = average_precision(scores, labels)
    p080 = precision_at_recall(scores, labels; floor = 0.80)
    band = [(f, precision_at_recall(scores, labels; floor = f)) for f in RECALL_BAND]
    r    = _rates(scores, labels, dev_thr)          # operational figures at the dev-fixed point
    bal  = project_metrics(r.tpr, r.fpr, 0.5)       # the same point projected to a balanced prior
    return (; auc, ap, p_at_080 = p080, band, at_thr = r, balanced = bal)
end

function emit_scores(ids, scores, labels)
    open(SCORES_CSV, "w") do io
        println(io, "serial_id,score,label")
        for (s, v, l) in zip(ids, scores, labels)
            @printf(io, "%d,%.6f,%d\n", s, v, l)
        end
    end
end

function emit_report(d, n, npos, nneg, dev_thr, dev_seed, deploy_sha, read_sha)
    gen = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
    r = d.at_thr; b = d.balanced
    open(joinpath(OUT_DIR, "lockbox_read.json"), "w") do io
        println(io, "{")
        println(io, "  \"generated\": \"$gen\",")
        println(io, "  \"generator\": \"scripts/read_lockbox.jl\",")
        println(io, "  \"deploy_sha256\": \"$deploy_sha\",")
        println(io, "  \"read_env_sha\": \"$read_sha\",")
        println(io, "  \"manifest_pin\": \"$MANIFEST_PIN\",")
        println(io, "  \"dev_seed\": $dev_seed,")
        println(io, "  \"dev_fixed_threshold\": $dev_thr,")
        println(io, "  \"n\": $n, \"n_pos\": $npos, \"n_neg\": $nneg,")
        println(io, "  \"auc\": $(d.auc), \"ap\": $(d.ap),")
        println(io, "  \"lockbox_internal_p_at_recall_080\": $(d.p_at_080.precision),")
        println(io, "  \"at_dev_threshold\": {\"precision\": $(r.precision), \"recall\": $(r.recall), " *
                    "\"f1\": $(r.f1), \"tp\": $(r.tp), \"fp\": $(r.fp), \"tn\": $(r.tn), \"fn\": $(r.fn)},")
        println(io, "  \"balanced_at_dev_threshold\": {\"precision\": $(b.precision), " *
                    "\"recall\": $(b.recall), \"f1\": $(b.f1)},")
        bandstr = join(["\"$(f)\": {\"precision\": $(p.precision), \"recall\": $(p.recall), " *
                        "\"threshold\": $(p.threshold)}" for (f, p) in d.band], ", ")
        println(io, "  \"lockbox_internal_band\": {$bandstr}")
        println(io, "}")
    end
    open(joinpath(OUT_DIR, "lockbox_read.md"), "w") do io
        println(io, "# Lockbox read — gem (seed $dev_seed), the single read (D32/D45)\n")
        println(io, "Generated $gen. Deploy bytes sha `$deploy_sha`. Manifest pin `$MANIFEST_PIN`.")
        println(io, "Read-once: every figure derives off the frozen `scores_lockbox.csv`.\n")
        println(io, "- Lockbox n $n ($npos pos / $nneg neg)")
        println(io, "- AUC $(round(d.auc, digits = 4))  AP $(round(d.ap, digits = 4))")
        println(io, "- Lockbox-internal p\\@recall-0.80 $(round(d.p_at_080.precision, digits = 4)) " *
                    "(ranking check vs dev 0.9227)")
        println(io, "- At the dev-fixed threshold $dev_thr (seed $dev_seed): precision " *
                    "$(round(r.precision, digits = 4)), recall $(round(r.recall, digits = 4)), " *
                    "F1 $(round(r.f1, digits = 4))")
    end
end

function main()
    args = ARGS
    dryrun = "--dry-run" in args
    dryrun || assert_consent(args)
    isfile(SCORES_CSV) &&
        error("$SCORES_CSV exists — the lockbox has been read; refusing a second read")
    mkpath(OUT_DIR)

    model_path = joinpath(ROOT, json_field(FREEZE, "model"))
    deploy_sha = assert_deploy_bytes(model_path)
    dev_thr  = parse(Float64, json_field(PIN, "confidence_min"))
    dev_seed = parse(Int, json_field(PIN, "chosen_seed"))
    read_sha = try readchomp(`git -C $ROOT rev-parse --short HEAD`) catch; "unknown" end

    rows = load_manifest(joinpath(EXP1, "manifest", "split_manifest_$(MANIFEST_PIN).csv"))
    assert_manifest(rows)
    store = open_tilestore(STORE_DIR)
    assert_store(store, rows)
    model, ps, st = load_deploy(model_path)

    if dryrun
        np = dev_forward_probe(model, ps, st, rows, store)
        nlock = count(r -> r.split === :lockbox, rows)
        @info "dry-run OK — lockbox NOT scored" deploy_sha dev_seed dev_thr dev_probe = np would_score = nlock
        return
    end

    @info "reading the lockbox ONCE" deploy_sha dev_seed dev_thr
    scores, labels = score_split(model, ps, st, rows, store, :lockbox;
                                 device = cpu_device(), batch_size = 128)
    ids = [r.serial_id for r in rows if r.split === :lockbox]
    emit_scores(ids, scores, labels)                       # the frozen artefact, written first
    d = derive(scores, labels, dev_thr)
    emit_report(d, length(labels), count(==(1), labels), count(==(0), labels),
                dev_thr, dev_seed, deploy_sha, read_sha)
    @printf("lockbox read done — AUC %.4f  AP %.4f  p@r0.80(internal) %.4f  at-dev-thr precision %.4f recall %.4f\n",
            d.auc, d.ap, d.p_at_080.precision, d.at_thr.precision, d.at_thr.recall)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
