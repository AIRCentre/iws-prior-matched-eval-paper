# Fig 5 — lockbox certification, and its out-of-time robustness. One precision-recall
# panel at the operational prior (pi = 0.05). The sealed-lockbox curve is the honest
# pre-deploy predictor; the fresh-holdout curve is the same deploy bytes and the same
# fixed threshold read ~10 days past the split-lock pin. Discrimination transfers
# (the curves nearly coincide, AUC 0.993 -> 0.987) but the FIXED operating point
# decays out-of-time — precision 0.93 -> 0.81, FPR ~3x — which is the thesis in one
# picture and what step 7 has to revalidate in production.
#
# Curve shapes come from the committed per-scene scores; every annotated number
# (threshold, AUC, precision, recall, FPR) is read from the committed summary reads,
# not restated here. The test proves the from-scores recomputation reproduces them.
#
# usage: julia --project=. lockbox_certification.jl [--outdir DIR]

using CSV, DataFrames, JSON3, Statistics
using CairoMakie
CairoMakie.activate!()

const PRIOR = 0.05

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, "experiments", "2026-07_aggregation", "results",
                        "lockbox", "lockbox_read.json")) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

function parse_outdir(args)
    i = findfirst(==("--outdir"), args)
    i !== nothing && i < length(args) ? args[i + 1] : @__DIR__
end

const REPO   = find_repo_root()
const AGG    = joinpath(REPO, "experiments", "2026-07_aggregation", "results")
const OUTDIR = parse_outdir(ARGS)

# ColorBrewer RdBu endpoints, FIGURES.md's two-series contrast; the second series is
# also dashed so it survives greyscale and colour-vision deficiency
const LOCKBOX = RGBf(0.129, 0.400, 0.674)   # #2166ac
const FRESH   = RGBf(0.839, 0.376, 0.302)   # #d6604d

prec_at_prior(tpr, fpr, pri) =
    (d = tpr * pri + fpr * (1 - pri); d == 0 ? 1.0 : tpr * pri / d)

# precision-recall curve at a fixed prior, traced by descending threshold so recall
# is monotone left-to-right; ties are advanced as one group
function pr_curve(scores, labels, prior)
    idx = sortperm(scores; rev = true)
    s = scores[idx]; y = labels[idx]
    nP = count(==(1), y); nN = length(y) - nP
    rec = Float64[]; prec = Float64[]
    tp = 0; fp = 0; i = 1; n = length(y)
    while i <= n
        j = i
        while j <= n && s[j] == s[i]
            y[j] == 1 ? (tp += 1) : (fp += 1)
            j += 1
        end
        tpr = tp / nP; fpr = fp / nN
        push!(rec, tpr); push!(prec, prec_at_prior(tpr, fpr, prior))
        i = j
    end
    (recall = rec, precision = prec)
end

function main()
    set_theme!(Theme(fontsize = 10,
        Axis = (xlabelsize = 11, ylabelsize = 11, xticklabelsize = 9, yticklabelsize = 9,
                titlesize = 12, spinewidth = 0.8, xtickwidth = 0.6, ytickwidth = 0.6)))

    lb = CSV.read(joinpath(AGG, "lockbox", "scores_lockbox.csv"), DataFrame)
    fr = CSV.read(joinpath(AGG, "fresh_holdout", "scores_fresh.csv"), DataFrame)

    lbj = JSON3.read(read(joinpath(AGG, "lockbox", "lockbox_read.json"), String))
    frj = JSON3.read(read(joinpath(AGG, "fresh_holdout", "fresh_holdout_read.json"), String))

    lbc = pr_curve(Float64.(lb.score), Int.(lb.label), PRIOR)
    frc = pr_curve(Float64.(fr.score), Int.(fr.label), PRIOR)

    # operating point + all annotated numbers straight from the committed reads
    thr      = lbj.dev_fixed_threshold
    lb_op    = (r = lbj.at_dev_threshold.recall, p = lbj.at_dev_threshold.precision)
    fr_op    = (r = frj.full.operational_at_prior.recall, p = frj.full.operational_at_prior.precision)
    lb_auc   = lbj.auc
    fr_auc   = frj.full.auc
    lb_fpr   = lbj.at_dev_threshold.fp / (lbj.at_dev_threshold.fp + lbj.at_dev_threshold.tn)
    fr_fpr   = frj.full.fpr

    fig = Figure(size = (580, 500))
    ax  = Axis(fig[1, 1];
               xlabel = "recall", ylabel = "precision (operational prior π = 0.05)")

    lines!(ax, lbc.recall, lbc.precision; color = LOCKBOX, linewidth = 1.5)
    lines!(ax, frc.recall, frc.precision; color = FRESH, linewidth = 1.5, linestyle = :dash)

    # the fixed operating point on each curve — the decay is the vertical gap
    lines!(ax, [lb_op.r, fr_op.r], [lb_op.p, fr_op.p];
           color = (:gray50, 0.7), linewidth = 0.9, linestyle = :dot)
    scatter!(ax, [lb_op.r], [lb_op.p]; color = LOCKBOX, markersize = 11)
    scatter!(ax, [fr_op.r], [fr_op.p]; color = FRESH, marker = :diamond, markersize = 12)

    text!(ax, lb_op.r + 0.012, lb_op.p + 0.007; text = "cell (2): P $(round(lb_op.p; digits=3)), R $(round(lb_op.r; digits=3))",
          align = (:left, :bottom), fontsize = 8.5, color = LOCKBOX)
    text!(ax, fr_op.r + 0.012, fr_op.p; text = "out-of-time: P $(round(fr_op.p; digits=3))",
          align = (:left, :center), fontsize = 8.5, color = FRESH)

    xlims!(ax, 0.4, 1.0)
    ylims!(ax, 0.4, 1.02)

    corner = "discrimination transfers:  AUC $(round(lb_auc; digits=3)) → $(round(fr_auc; digits=3))\n" *
             "fixed operating point (θ = $(round(thr; digits=3))) decays:\n" *
             "FPR $(round(100lb_fpr; digits=2))% → $(round(100fr_fpr; digits=2))% at π = 0.05"
    text!(ax, 0.65, 0.42; text = corner, align = (:left, :bottom), fontsize = 8.5, color = :gray25)

    elems = [
        LineElement(color = LOCKBOX, linewidth = 1.5),
        LineElement(color = FRESH, linewidth = 1.5, linestyle = :dash),
    ]
    axislegend(ax, elems,
               ["sealed lockbox (n 30,740)", "fresh holdout, out-of-time (n 11,843)"];
               position = :lb, framevisible = true, framewidth = 0.6, labelsize = 8.5,
               rowgap = 2, padding = (6, 6, 4, 4))

    mkpath(OUTDIR)
    pdf = joinpath(OUTDIR, "lockbox_certification.pdf")
    png = joinpath(OUTDIR, "lockbox_certification.png")
    save(pdf, fig; pt_per_unit = 1)
    save(png, fig; px_per_unit = 3)
    @assert isfile(pdf) && isfile(png) "outputs not written"
    println("wrote $pdf and $png")
end

main()
