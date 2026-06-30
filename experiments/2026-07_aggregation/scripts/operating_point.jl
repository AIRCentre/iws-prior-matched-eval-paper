#!/usr/bin/env julia
# operating_point.jl - choose and record gem's operational operating point (iws-13 step 6,
# D35 / D45 (4) / D50). DISTINCT from the recall-0.80 ranking pin (deploy_pin.json): D35 splits
# the two roles - the recall floor is the fixed ranking yardstick, the operational point is the
# deployment dial, chosen at promotion from the recall-floor band {0.70, 0.75, 0.80, 0.85}
# against the cross-model FN core (fn_core.json, step 4) so the recall forgone above the floor is
# the recoverable (stochastic) kind, not a permanent blind spot.
#
# The choice is made on DEV and only PROJECTED onto the lockbox. The dev-fixed threshold is handed
# in from deploy_pin.json (seed 23, the median-dev-precision deploy seed) and cross-checked against
# the committed dev band in fn_core.json; it is NEVER selected on the lockbox - the headline set
# does not pick its own operating point (the eval.jl discipline). Here we only ever call confusion()
# at a handed-in threshold, never precision_at_recall on the lockbox. The lockbox scores are the
# FROZEN scores_lockbox.csv from the single read (D49); nothing is re-run, no model is loaded, no
# consent is needed (D50).
#
# Decision (D50, confirmed): ship at the recall-0.80 dev-fixed threshold. The band below 0.80 would
# operate the service below the project's stated recall floor - a GOALS/D45 floor revision, not a
# step-6 call (D45 rejected lowering the floor to flatter precision); 0.85 trades precision down for
# recall the floor does not require, against the precision-first regime. 0.80 is the recall-maximal
# point consistent with the floor guard, and its forgone recall is dominantly stochastic
# (fn_core.json band). The FP relief a load-pressed validator wants is already a per-session lever
# (validator-queue confidence_min, iws-2/D45 (2)), so it needs no default cut.
#
# This produces cell (2) of the three-number reporting axis (D07) at the chosen point: the
# operational-prior precision/recall/F1, scored on the lockbox composed at the ~5% prior (D05/D22).
#
# Caveats carried into the artefact:
#   - FN direction (D48, load-bearing): the dev forgone split is on the verified-unanimous pool, so
#     "dominantly stochastic/recoverable" UNDER-states the operational systematic-miss rate - which
#     argues against tightening below the floor, not for it.
#   - FP direction (critique #9): the lockbox negatives are the verified pool (the validator-burden
#     population), not a live-stream sample, so the projected precision is the honest pre-deploy
#     predictor (cell 2), not the operational number (cell 3, post-deployment).
#
# Dev choice, lockbox projection, CPU, scores off disk - nothing re-run, no consent.
#
#   julia --project=<iter3 analysis> operating_point.jl [--outdir DIR]

using CSV, DataFrames, JSON3, Printf, Dates, CairoMakie

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
const RESULTS = joinpath(EXP3, "results")
const FN_CORE = joinpath(RESULTS, "fn_core.json")
const DEPLOY_PIN = joinpath(RESULTS, "deploy_pin.json")
const LOCKBOX_READ = joinpath(RESULTS, "lockbox", "lockbox_read.json")
const SCORES_LOCKBOX = joinpath(RESULTS, "lockbox", "scores_lockbox.csv")
const PIN = "20260621T120557Z"
const FLOOR = 0.80

include(joinpath(ROOT, "src", "metrics.jl"))   # confusion (the harness primitive; score >= threshold)

# ---- load (all frozen, off disk) ----------------------------------------------

function load_lockbox(path)
    df = CSV.read(path, DataFrame)
    return Float64.(df.score), Int.(df.label)
end

# ---- projection ---------------------------------------------------------------

# project ONE dev-fixed threshold onto the lockbox scores. confusion() is the harness primitive
# (predict positive iff score >= threshold); precision/recall/f1/fpr read straight off the counts,
# and because the lockbox is composed at the operational ~5% prior these ARE the operational-prior
# figures (eval.jl _rates / D05/D22). The threshold is an ARGUMENT - never derived here.
function project(scores, labels, threshold)
    c = confusion(scores, labels, threshold)
    prec = (c.tp + c.fp) == 0 ? 0.0 : c.tp / (c.tp + c.fp)
    rec  = (c.tp + c.fn) == 0 ? 0.0 : c.tp / (c.tp + c.fn)
    f1   = (prec + rec) == 0 ? 0.0 : 2 * prec * rec / (prec + rec)
    fpr  = (c.fp + c.tn) == 0 ? 0.0 : c.fp / (c.fp + c.tn)
    return (tp = c.tp, fp = c.fp, tn = c.tn, fn = c.fn,
            precision = prec, recall = rec, f1 = f1, fpr = fpr)
end

# the dev-fixed threshold for the chosen operating point comes from deploy_pin.json (seed 23,
# recall-0.80) and MUST match the committed dev band in fn_core.json at the floor recall - the
# drift guard. This is the only place the chosen threshold is fixed, and it is dev-sourced; there
# is no path that reads a threshold off the lockbox.
function chosen_threshold(pin, dev_band; floor = FLOOR)
    Float64(pin.recall_floor) == floor ||
        error("deploy_pin recall_floor $(pin.recall_floor) != step-6 floor $floor")
    t = Float64(pin.confidence_min)
    row = only([r for r in dev_band if isapprox(Float64(r.recall), floor; atol = 1e-9)])
    isapprox(Float64(row.threshold), t; atol = 1e-4) ||
        error("deploy_pin threshold $t disagrees with fn_core dev band floor threshold $(row.threshold) - drift")
    return t
end

# ---- run ----------------------------------------------------------------------

function parse_args(args)
    outdir = RESULTS
    i = 1
    while i <= length(args)
        if args[i] == "--outdir"; outdir = args[i + 1]; i += 2
        else error("unknown argument: $(args[i])") end
    end
    return outdir
end

function main()
    outdir = parse_args(ARGS)
    figdir = joinpath(outdir, "figures"); mkpath(figdir)

    fncore = JSON3.read(read(FN_CORE, String))
    pin    = JSON3.read(read(DEPLOY_PIN, String))
    lbread = JSON3.read(read(LOCKBOX_READ, String))
    scores, labels = load_lockbox(SCORES_LOCKBOX)

    # the projection runs on the SAME frozen scores the single read froze - assert it
    n = length(scores); npos = count(==(1), labels); nneg = n - npos
    n == Int(lbread.n) || error("scores_lockbox row count $n != lockbox_read n $(lbread.n)")
    npos == Int(lbread.n_pos) || error("lockbox positives $npos != lockbox_read n_pos $(lbread.n_pos)")
    isapprox(Float64(pin.confidence_min), Float64(lbread.dev_fixed_threshold); atol = 1e-9) ||
        error("deploy_pin confidence_min != lockbox_read dev_fixed_threshold - artefacts disagree")

    dev_band = fncore.band_deploy_seed     # the step-4 feed: dev thresholds + forgone split (D48)
    deploy_seed = Int(fncore.deploy_seed)

    t_star = chosen_threshold(pin, dev_band)     # dev-sourced, drift-checked

    # the decision table: each band row carries the dev forgone split (from fn_core) beside the
    # lockbox projection at that row's dev-fixed threshold (computed here off the frozen scores)
    table = NamedTuple[]
    for r in dev_band
        proj = project(scores, labels, Float64(r.threshold))
        push!(table, (recall_dev = Float64(r.recall), threshold = Float64(r.threshold),
                      dev_forgone = Int(r.forgone),
                      dev_systematic_core = Int(r.systematic_core),
                      dev_systematic_gem = Int(r.systematic_gem),
                      dev_stochastic = Int(r.stochastic_core),
                      lb_precision = proj.precision, lb_recall = proj.recall, lb_f1 = proj.f1,
                      lb_tp = proj.tp, lb_fp = proj.fp, lb_tn = proj.tn, lb_fn = proj.fn,
                      lb_fpr = proj.fpr))
    end

    chosen = only([row for row in table if isapprox(row.threshold, t_star; atol = 1e-9)])

    summary = (pin = PIN, generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        generator = "scripts/operating_point.jl",
        deploy_sha256 = String(lbread.deploy_sha256),
        deploy_seed = deploy_seed, recall_floor = FLOOR,
        lockbox = (n = n, n_pos = npos, n_neg = nneg,
                   auc = Float64(lbread.auc), ap = Float64(lbread.ap)),
        chosen = (recall_floor = FLOOR, dev_fixed_threshold = t_star,
                  source = "deploy_pin.json confidence_min (seed $deploy_seed, recall-0.80 dev), cross-checked against fn_core dev band",
                  cell2_operational = (precision = chosen.lb_precision, recall = chosen.lb_recall, f1 = chosen.lb_f1),
                  lockbox_confusion = (tp = chosen.lb_tp, fp = chosen.lb_fp, tn = chosen.lb_tn, fn = chosen.lb_fn),
                  lockbox_fpr = chosen.lb_fpr),
        band = table,
        per_session_lever = "Operating point ships as the validator-queue confidence_min band recommendation (iws-2 / D45(2)), not a predict() recut; a load-pressed validator tightens their own session without a default recall cut.",
        caveats = (fn_direction = "the dev forgone split is on the verified-unanimous pool, so 'dominantly stochastic/recoverable' under-states the operational systematic-miss rate (load-bearing; D48); argues against tightening below the floor.",
                   fp_direction = "lockbox negatives are the verified pool (validator-burden population), not a live-stream sample (critique #9); the projected precision is cell (2), the honest pre-deploy predictor, not the operational number (cell 3, post-deployment)."))

    write_json(outdir, summary)
    write_md(outdir, summary, table)
    make_figure(joinpath(figdir, "operating_point"), table, chosen)

    @printf("\nchosen operating point: recall-floor %.2f, dev-fixed threshold %.6f (seed %d)\n",
            FLOOR, t_star, deploy_seed)
    @printf("cell (2) on lockbox: precision %.4f  recall %.4f  f1 %.4f  (fp %d / tn %d)\n",
            chosen.lb_precision, chosen.lb_recall, chosen.lb_f1, chosen.lb_fp, chosen.lb_tn)
    println("band (dev recall / dev-fixed thr / lockbox precision / lockbox recall / fp):")
    for row in table
        @printf("  %.2f  %.6f  %.4f  %.4f  %4d\n",
                row.recall_dev, row.threshold, row.lb_precision, row.lb_recall, row.lb_fp)
    end
end

function write_json(outdir, s)
    open(joinpath(outdir, "operating_point.json"), "w") do io
        JSON3.pretty(io, s)
    end
end

function write_md(outdir, s, table)
    open(joinpath(outdir, "operating_point.md"), "w") do io
        println(io, "# Operational operating point - gem (seed $(s.deploy_seed)) (iws-13 step 6)\n")
        println(io, "Generated $(s.generated) * `scripts/operating_point.jl` * frozen dev split ",
                    "`$(s.pin)` * lockbox scores `results/lockbox/scores_lockbox.csv` (the single read, D49) ",
                    "* deploy bytes `$(s.deploy_sha256[1:12])`. The operational operating point is chosen on ",
                    "DEV from the recall-floor band against the FN core (D35/D48) and PROJECTED onto the ",
                    "frozen lockbox scores - no second read, no model, no consent (D50). Distinct from the ",
                    "recall-0.80 ranking pin: this is the deployment dial.\n")
        println(io, "## Decision\n")
        @printf(io, "**Ship at the recall-%.2f dev-fixed threshold %.6f** (seed %d, `deploy_pin.json` ",
                FLOOR, s.chosen.dev_fixed_threshold, s.deploy_seed)
        println(io, "`confidence_min`, cross-checked against the `fn_core.json` dev band).\n")
        @printf(io, "Cell (2), operational-prior on the lockbox at the chosen point: **precision %.4f, recall %.4f, F1 %.4f** ",
                s.chosen.cell2_operational.precision, s.chosen.cell2_operational.recall, s.chosen.cell2_operational.f1)
        @printf(io, "(fp %d / tn %d, FP-rate %.2f%%; lockbox n %d, AUC %.4f, AP %.4f).\n\n",
                s.chosen.lockbox_confusion.fp, s.chosen.lockbox_confusion.tn, 100 * s.chosen.lockbox_fpr,
                s.lockbox.n, s.lockbox.auc, s.lockbox.ap)
        println(io, "The band below 0.80 would operate below the project's stated recall floor (a GOALS/D45 ",
                    "floor revision, not a step-6 call - D45 rejected lowering the floor to flatter precision); ",
                    "0.85 trades precision down for recall the floor does not require, against precision-first. ",
                    "0.80 is the recall-maximal point consistent with the floor guard, its forgone recall ",
                    "dominantly stochastic (below). The FP relief a load-pressed validator wants is already a ",
                    "per-session lever (validator-queue `confidence_min`, iws-2/D45(2)), so no default cut is needed.\n")
        println(io, "## The band: dev forgone split vs lockbox projection (dev-fixed thresholds)\n")
        println(io, "| dev recall | dev-fixed thr | dev forgone | systematic (core) | stochastic | lockbox precision | lockbox recall | lockbox F1 | lockbox fp | FP-rate |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|")
        for row in table
            star = isapprox(row.threshold, s.chosen.dev_fixed_threshold; atol = 1e-9) ? " **(ship)**" : ""
            @printf(io, "| %.2f%s | %.6f | %d | %d | %d | %.4f | %.4f | %.4f | %d | %.2f%% |\n",
                    row.recall_dev, star, row.threshold, row.dev_forgone, row.dev_systematic_core,
                    row.dev_stochastic, row.lb_precision, row.lb_recall, row.lb_f1, row.lb_fp, 100 * row.lb_fpr)
        end
        println(io, "\nDev recall targets do not map to identical lockbox recalls (the threshold is dev-fixed, ",
                    "the lockbox a separate draw at the same prior) - the threshold-fixed-on-dev, ",
                    "projected-onto-the-lockbox discipline, not a recalibration.\n")
        println(io, "## Caveats\n")
        println(io, "- FN direction: ", s.caveats.fn_direction)
        println(io, "- FP direction: ", s.caveats.fp_direction)
    end
end

# Two panels: the lockbox projection of precision and recall across the dev-fixed band points
# (the chosen 0.80 marked), and the validator load (lockbox false positives) at each, the chosen
# bar highlighted - so the cost of moving the dial reads off directly.
function make_figure(base, table, chosen)
    xs = collect(1:length(table))
    xt = [@sprintf("%.2f", r.recall_dev) for r in table]
    prec = [r.lb_precision for r in table]
    rec  = [r.lb_recall for r in table]
    fp   = [r.lb_fp for r in table]
    ci = findfirst(r -> isapprox(r.threshold, chosen.threshold; atol = 1e-9), table)

    fig = Figure(size = (860, 380))

    ax1 = Axis(fig[1, 1]; xlabel = "dev recall operating point", ylabel = "lockbox (operational prior)",
               title = "Projected precision and recall", xticks = (xs, xt))
    lines!(ax1, xs, prec; color = :steelblue)
    scatter!(ax1, xs, prec; color = :steelblue, label = "precision")
    lines!(ax1, xs, rec; color = :darkorange)
    scatter!(ax1, xs, rec; color = :darkorange, label = "recall")
    vlines!(ax1, [ci]; color = (:gray40, 0.6), linestyle = :dash)
    hlines!(ax1, [FLOOR]; color = (:crimson, 0.5), linestyle = :dot)
    axislegend(ax1; position = :rc, framevisible = true)

    ax2 = Axis(fig[1, 2]; xlabel = "dev recall operating point", ylabel = "lockbox false positives",
               title = "Validator load (false positives)", xticks = (xs, xt))
    barplot!(ax2, xs, fp; color = (:steelblue, 0.6))
    barplot!(ax2, [ci], [fp[ci]]; color = :crimson)
    text!(ax2, ci, fp[ci]; text = "  ship (0.80)", fontsize = 10, color = :crimson, align = (:left, :bottom))

    Label(fig[2, :], "operating point chosen on dev, projected onto the frozen lockbox scores; ships as a per-session confidence_min recommendation (iws-2)";
          fontsize = 9, color = :gray40, tellwidth = false)

    save(base * ".pdf", fig)
    save(base * ".png", fig; px_per_unit = 2)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
