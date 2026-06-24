#!/usr/bin/env julia
# convergence_probe.jl — find the training length for the iteration-1 factorial
# (S6, iws-1). Runs all four cells A/C/D/E at seed 11 on the L4 over a generous
# probe budget, scoring the dev split every --eval-every steps through eval.jl's
# score_split + metrics.jl, and writes one dev curve covering all four cells.
#
# The probe trains under a constant-LR schedule (linear warmup, then hold at peak),
# NOT the cosine the production runs use, so the dev-AUC plateau reflects intrinsic
# convergence at a fixed LR rather than the LR annealing to ~0 (which would confound
# the read; a mid-cosine point also would not match a real cosine run of that
# length). It does NOT set CONTROLS.total_steps: that is a deliberate controls.jl
# edit, read off this curve under the pre-registered rule — the step S by which every
# cell's dev AUC has reached and held within 0.005 of its probe maximum; total_steps
# = S plus one wide-pool epoch of margin, never below the one-epoch traversal floor
# (5,069 steps at batch 32). The production runs then use cosine-over-total_steps
# (the train.jl default), fine-tuning into the optimum. Recorded as a decision (D28).
#
#   julia --project=<harness> convergence_probe.jl [--steps N] [--eval-every K] [--out CSV]
#
# Reads the tile store + manifest only. GPU by default; the runs are nondeterministic
# by design (D26), which is immaterial to a plateau read.

using Printf, Dates

const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", "..", ".."))
const EXP  = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")

include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(ROOT, "src", "preprocess.jl"))
include(joinpath(ROOT, "src", "data.jl"))
include(joinpath(ROOT, "src", "losses.jl"))
include(joinpath(ROOT, "src", "metrics.jl"))
include(joinpath(ROOT, "src", "serialize.jl"))
include(joinpath(ROOT, "src", "eval.jl"))
include(joinpath(ROOT, "src", "train.jl"))
include(joinpath(EXP, "config", "controls.jl"))
include(joinpath(EXP, "config", "arms.jl"))

function parse_args(args)
    steps      = 30000
    eval_every = 1000
    stamp      = Dates.format(now(UTC), dateformat"yyyymmddTHHMMSSZ")
    out        = joinpath(EXP, "results", "probe_curve_$(stamp).csv")
    manifest   = joinpath(EXP, "manifest", "split_manifest_20260621T120557Z.csv")
    store_dir  = "/config/projects/iws-classifier/tilestore"
    i = 1
    while i <= length(args)
        a = args[i]
        if     a == "--steps";      steps = parse(Int, args[i + 1]);      i += 2
        elseif a == "--eval-every"; eval_every = parse(Int, args[i + 1]); i += 2
        elseif a == "--out";        out = args[i + 1];                    i += 2
        elseif a == "--manifest";   manifest = args[i + 1];               i += 2
        elseif a == "--store";      store_dir = args[i + 1];              i += 2
        else error("unknown argument: $a")
        end
    end
    return steps, eval_every, out, manifest, store_dir
end

function main()
    steps, eval_every, out, manifest_path, store_dir = parse_args(ARGS)
    check_config()

    rows = load_manifest(manifest_path)
    assert_manifest(rows)
    store = open_tilestore(store_dir)
    assert_store(store, rows)

    n_dev = count(r -> r.split === :dev, rows)
    @info "probe" steps eval_every cells = collect(keys(ARMS)) dev = n_dev out = basename(out)

    mkpath(dirname(out))
    open(out, "w") do io
        # dev_bce is the cell's own weighted objective on dev (mirrors training);
        # dev_auc is the cross-cell, weight-invariant signal the plateau rule reads.
        println(io, "cell,step,dev_auc,dev_ap,dev_prec_at_080,dev_recall_at_080,dev_bce")
    end

    seed = 11
    for cell in keys(ARMS)
        arm = ARMS[cell]
        (w_pos, w_neg), eff_prior = cell_weights(arm, rows)
        @info "probe cell" cell variety = arm.variety ratio = arm.ratio eff_prior

        hook = (step, model, ps, st) -> begin
            s, y = score_split(model, ps, st, rows, store, :dev)
            auc = roc_auc(s, y)
            ap  = average_precision(s, y)
            pr  = precision_at_recall(s, y; floor = 0.80)
            bce = weighted_bce(s, Float32.(y); w_pos = w_pos, w_neg = w_neg)
            open(out, "a") do io
                @printf(io, "%s,%d,%.5f,%.5f,%.5f,%.5f,%.5f\n",
                        cell, step, auc, ap, pr.precision, pr.recall, bce)
            end
            @printf("    [%s] step %6d  dev AUC %.4f  p@r0.80 %.4f  dev BCE %.5f\n",
                    cell, step, auc, pr.precision, bce)
        end

        out_dir = joinpath(EXP, "results", "probe_runs", "$(cell)_seed$(seed)")
        train_cell(rows, store, arm, seed;
                   total_steps = steps, out_dir = out_dir,
                   peak = Float32(CONTROLS.peak_lr), warmup_frac = Float32(CONTROLS.warmup_frac),
                   schedule = :warmup_constant, batch_size = CONTROLS.batch_size,
                   log_every = 200, eval_hook = hook, eval_every = eval_every)
    end
    @info "probe complete" out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
