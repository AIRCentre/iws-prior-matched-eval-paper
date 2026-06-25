#!/usr/bin/env julia
# arm_b_calibration.jl - S8: post-hoc prior correction over the balanced cells' dev scores
# (iws-1). Saerens adjustment from the effective training prior (0.5 for the balanced cells A
# and D) to the operational prior (CONTROLS.scoring_prior), on the committed scores_dev.csv -
# no retrain, no GPU. Arm B is the calibrated baseline A plus the calibrated winner D (the D07
# honest-probability leg), per D31.
#
# It establishes three things, none of them a precision number - calibration is monotone (D31):
#   - precision@recall-0.80, ROC-AUC and the operating-point confusion are unchanged by the
#     correction (asserted to tolerance, not argued), discharging the decision rule's
#     beats-Arm-B clause by computation;
#   - the raw probabilities are over-confident on the 5% stream and the correction puts them on
#     the diagonal (ECE / Brier / NLL, reliability curve) - the H1 refutation as a recoverable
#     score-shift;
#   - the EM-recovered prior lands near the operational ~5% blind to labels - a corroboration.
#
#   julia --project=experiments/2026-06_prior-aware-retrain/analysis \
#         experiments/2026-06_prior-aware-retrain/scripts/arm_b_calibration.jl
#
# Reads results/runs/{A,D}_seed*/scores_dev.csv and the split manifest; writes, under results/:
# arm_b_calibration.csv, arm_b_summary.md, arm_b_priors.json, figures/arm_b_reliability.{pdf,png}.
# Every number lives in those artefacts; each carries the data manifest pin and the code SHA
# that produced it, so the chain FINDINGS -> artefact -> this script -> scores/manifest is closed.

using CSV, DataFrames, Statistics, Printf, Dates, JSON3
using CairoMakie

const HERE     = @__DIR__
const ROOT     = normpath(joinpath(HERE, "..", "..", ".."))
const EXP      = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")
const RUNS     = joinpath(EXP, "results", "runs")
const RESULTS  = joinpath(EXP, "results")
const FIGS     = joinpath(RESULTS, "figures")
const PIN      = "20260621T120557Z"
const MANIFEST = joinpath(EXP, "manifest", "split_manifest_$(PIN).csv")

include(joinpath(ROOT, "src", "metrics.jl"))     # roc_auc, precision_at_recall, confusion
include(joinpath(ROOT, "src", "losses.jl"))      # effective_prior
include(joinpath(ROOT, "src", "calibrate.jl"))   # saerens_adjust, saerens_em, ece, brier, nll, reliability_bins
include(joinpath(EXP, "config", "controls.jl"))  # CONTROLS.scoring_prior
include(joinpath(EXP, "config", "arms.jl"))      # ARMS, SEEDS

const CELLS = ("A", "D")    # the balanced cells: deployed-recipe baseline, and the S9 winner

function manifest_counts()
    man = CSV.read(MANIFEST, DataFrame)
    split = String.(man.split)
    label = Int.(man.label)
    counts = Dict{String,Tuple{Int,Int}}()
    for s in ("train", "dev", "lockbox")
        m = split .== s
        counts[s] = (count(label[m] .== 1), count(label[m] .== 0))
    end
    return counts
end

function load_scores(cell, seed)
    path = joinpath(RUNS, "$(cell)_seed$(seed)", "scores_dev.csv")
    isfile(path) || error("missing scores file: $path")
    df = CSV.read(path, DataFrame)
    return Float64.(df.score), Int.(df.label), path
end

function write_summary(path, agg, π_src, π_tgt, sha, gen)
    open(path, "w") do io
        println(io, "# Arm B - calibration cross-check (S8, iws-1)")
        println(io)
        println(io, "Saerens post-hoc prior correction over the balanced cells' dev scores, from the")
        println(io, "effective training prior π_src = $(round(π_src; digits=3)) to the operational prior")
        println(io, "π_tgt = $(round(π_tgt; digits=3)). No retrain. Generated $(gen) at source $(sha),")
        println(io, "data pin $(PIN). Per-seed numbers in `arm_b_calibration.csv`; recovered priors in")
        println(io, "`arm_b_priors.json`; reliability curves in `figures/arm_b_reliability.{pdf,png}`.")
        println(io)
        println(io, "Calibration is a monotone transform, so precision@recall-0.80, ROC-AUC and the")
        println(io, "operating-point confusion are unchanged by construction - asserted to 1e-9 in the")
        println(io, "driver, per (cell, seed). Arm B therefore moves no headline number; it makes the")
        println(io, "probabilities honest (the D07 leg) and discharges the decision rule's beats-Arm-B")
        println(io, "clause by computation (D31).")
        println(io)
        println(io, "| cell | ECE raw->cal | Brier raw->cal | NLL raw->cal | p@r0.80 (fixed) | EM prior |")
        println(io, "|---|---|---|---|---|---|")
        for c in ("A", "D")
            a = agg[c]
            @printf(io, "| %s | %.4f -> %.4f | %.4f -> %.4f | %.4f -> %.4f | %.4f ± %.4f | %.4f |\n",
                    c, a.ece_raw, a.ece_cal, a.brier_raw, a.brier_cal, a.nll_raw, a.nll_cal,
                    a.p_at_r80, a.p_at_r80_sd, a.em_prior)
        end
        println(io)
        println(io, "Reading: the raw scores are over-confident on the 5% dev set (the balanced-training")
        println(io, "score-shift, S9); the correction lowers ECE/Brier/NLL while leaving precision@recall")
        println(io, "fixed. The EM-recovered prior, blind to labels, lands near the operational ~5%.")
        println(io, "Coverage caveat (PLAN critique #4): dev negatives are verified-pool, not stream.")
        println(io, "Refs: saerens2002 (adjustment + EM), heiser2021 / dockes2021 (evaluation under shift).")
    end
end

function make_figure(pools)
    fig = Figure(size = (920, 460))
    Label(fig[0, 1:2], "Arm B: reliability before and after Saerens prior-correction (dev, π = 0.05)";
          fontsize = 16, font = :bold)
    for (k, c) in enumerate(CELLS)
        ax = Axis(fig[1, k]; title = "Cell $(c)", xlabel = "predicted probability",
                  ylabel = k == 1 ? "empirical positive rate" : "",
                  limits = (0, 1, 0, 1), aspect = 1)
        lines!(ax, [0, 1], [0, 1]; color = :gray70, linestyle = :dash, label = "ideal")
        rb_raw = reliability_bins(pools[c].raw, pools[c].y; nbins = 12)
        rb_cal = reliability_bins(pools[c].cal, pools[c].y; nbins = 12)
        scatterlines!(ax, rb_raw.conf, rb_raw.freq; color = :firebrick, marker = :circle, label = "raw")
        scatterlines!(ax, rb_cal.conf, rb_cal.freq; color = :steelblue, marker = :rect,
                      label = "Saerens-corrected")
        k == 2 && axislegend(ax; position = :rb, framevisible = false)
    end
    for ext in ("pdf", "png")
        save(joinpath(FIGS, "arm_b_reliability.$(ext)"), fig)
    end
end

function main()
    t0 = time()
    mkpath(FIGS)
    sha = try
        readchomp(`git -C $ROOT rev-parse --short HEAD`)
    catch
        "nogit"
    end
    gen = Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS")

    counts = manifest_counts()
    dev_pos, dev_neg = counts["dev"]
    tr_pos, tr_neg = counts["train"]
    @assert (dev_pos, dev_neg) == (865, 16435) "dev counts moved from D24: $((dev_pos, dev_neg))"
    @assert (tr_pos, tr_neg) == (4466, 81104) "train counts moved from D24: $((tr_pos, tr_neg))"

    π_src = effective_prior(:balanced, tr_pos, tr_neg)      # 0.5 for the balanced cells A and D
    π_tgt = CONTROLS.scoring_prior                          # 0.05
    @assert π_src ≈ 0.5
    @assert π_tgt ≈ 0.05

    rows = NamedTuple[]
    pools = Dict(c => (raw = Float64[], cal = Float64[], y = Int[]) for c in CELLS)

    for cell in CELLS, seed in SEEDS
        p, y, path = load_scores(cell, seed)
        @assert length(p) == dev_pos + dev_neg "$(cell) seed $(seed): $(length(p)) rows"
        @assert count(==(1), y) == dev_pos
        @assert count(==(0), y) == dev_neg

        q = saerens_adjust(p, π_src, π_tgt)
        em = saerens_em(p, π_src)

        auc_r = roc_auc(p, y); auc_c = roc_auc(q, y)
        par_r = precision_at_recall(p, y; floor = 0.80)
        par_c = precision_at_recall(q, y; floor = 0.80)
        c_r = confusion(p, y, par_r.threshold)
        c_c = confusion(q, y, par_c.threshold)

        # The monotone invariance, demonstrated rather than argued (D31).
        @assert isapprox(auc_r, auc_c; atol = 1e-9) "AUC moved under calibration"
        @assert isapprox(par_r.precision, par_c.precision; atol = 1e-9) "precision@recall moved"
        @assert par_r.recall == par_c.recall "recall moved"
        @assert (c_r.tp, c_r.fp, c_r.tn, c_r.fn) == (c_c.tp, c_c.fp, c_c.tn, c_c.fn) "operating point moved"

        push!(rows, (
            cell = cell, seed = seed, n = length(p), n_pos = dev_pos, n_neg = dev_neg,
            pi_src = π_src, pi_tgt = π_tgt, em_prior = em.prior, em_iters = em.iters,
            em_converged = em.converged,
            auc = auc_r, p_at_r80 = par_r.precision, recall = par_r.recall,
            threshold_raw = par_r.threshold, threshold_cal = par_c.threshold,
            ece_raw = ece(p, y), ece_cal = ece(q, y),
            brier_raw = brier(p, y), brier_cal = brier(q, y),
            nll_raw = nll(p, y), nll_cal = nll(q, y),
            manifest_pin = PIN, source_sha = sha, generated = gen,
            scores = relpath(path, ROOT),
        ))

        append!(pools[cell].raw, p); append!(pools[cell].cal, q); append!(pools[cell].y, y)
        @printf("  %s seed %2d  ECE %.4f -> %.4f  Brier %.4f -> %.4f  EM prior %.4f  (p@r0.80 %.4f, fixed)\n",
                cell, seed, rows[end].ece_raw, rows[end].ece_cal,
                rows[end].brier_raw, rows[end].brier_cal, em.prior, par_r.precision)
    end

    df = DataFrame(rows)
    CSV.write(joinpath(RESULTS, "arm_b_calibration.csv"), df)

    agg = Dict{String,Any}()
    for c in CELLS
        sub = df[df.cell .== c, :]
        agg[c] = (ece_raw = mean(sub.ece_raw), ece_cal = mean(sub.ece_cal),
                  brier_raw = mean(sub.brier_raw), brier_cal = mean(sub.brier_cal),
                  nll_raw = mean(sub.nll_raw), nll_cal = mean(sub.nll_cal),
                  p_at_r80 = mean(sub.p_at_r80), p_at_r80_sd = std(sub.p_at_r80),
                  em_prior = mean(sub.em_prior), em_prior_sd = std(sub.em_prior))
    end

    priors = Dict("manifest_pin" => PIN, "source_sha" => sha, "generated" => gen,
                  "pi_src" => π_src, "pi_tgt" => π_tgt,
                  "em_recovered" => Dict(c => agg[c].em_prior for c in CELLS))
    open(joinpath(RESULTS, "arm_b_priors.json"), "w") do io
        JSON3.pretty(io, JSON3.write(priors))
    end

    write_summary(joinpath(RESULTS, "arm_b_summary.md"), agg, π_src, π_tgt, sha, gen)
    make_figure(pools)

    @printf("done in %.1fs - %d runs (%s), artefacts in results/\n",
            time() - t0, nrow(df), join(CELLS, "/"))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
