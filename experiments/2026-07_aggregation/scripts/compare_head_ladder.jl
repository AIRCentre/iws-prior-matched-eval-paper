#!/usr/bin/env julia
# compare_head_ladder.jl - AH2 read (iteration-3, iws-12). Consolidates the three
# aggregation heads against the promoted width(m=2) baseline, applies the pre-registered
# decision rule, and builds the interpretive figure set. Dev only, CPU, no GPU: reads
# each run's scores_dev.csv and recomputes everything from the raw scores, so the band
# and the curves are ours to defend rather than read off a stored point.
#
# The baseline is iteration-2's promoted width net (not re-run, D42), read from the
# iteration-2 runs dir; the candidates are the three heads in the iteration-3 runs dir.
# precision at the 0.80 floor is the ranking bar (D08/D35); the full
# {0.70, 0.75, 0.80, 0.85} band is the reported axis (D35). Each head is contrasted
# against width seed-paired - the pairing removes the shared data draw, leaving training
# stochasticity, the SE the promotion margin was sized against (power_check, ~0.02). The
# rule: beat width by more than the seed-paired 95% CI (paired-delta CI lower bound clears
# zero); ties (CI straddling zero) escalate to nine seeds or a secondary axis (PLAN). The
# within-ladder marginal (attn2 - attn) reads whether the second attention layer pays.
#
# Figures (all four models, off the committed dev scores):
#   ladder.{pdf,png}      - precision band + seed-paired delta-vs-width contrasts
#   pr_curves.{pdf,png}   - dev PR curves (the curve average_precision integrates)
#   roc_curves.{pdf,png}  - dev ROC curves
#   score_hist.{pdf,png}  - per-model positive/negative score distributions
# The PR/ROC/histogram views pool the five seeds' scores per model - one representative
# curve on a common grid; the promotion statistics stay seed-paired. Caveat carried on
# every score-distribution view: dev negatives are the verified pool, not a live-stream
# sample (PLAN critique #4) - the FP profile is the validator-burden population.
#
#   julia --project=<iter3 analysis> compare_head_ladder.jl [--allow-partial] [--outdir DIR]
#
# --allow-partial summarises whichever heads are complete (5/5 seeds), for a peek while
# the run is still going; width (the baseline) is always required complete.

using CSV, DataFrames, CairoMakie, JSON3, Statistics, Dates, Printf

const HERE  = @__DIR__
const ITER3 = normpath(joinpath(HERE, ".."))                  # experiments/2026-07_aggregation
const ROOT  = normpath(joinpath(ITER3, "..", ".."))           # lab repo root
const RUNS3 = joinpath(ITER3, "results", "runs")              # head runs (this iteration)
const RUNS2 = normpath(joinpath(ITER3, "..", "2026-07_architecture", "results", "runs"))
const PIN   = "20260621T120557Z"

include(joinpath(ROOT, "src", "metrics.jl"))   # precision_at_recall, roc_auc, average_precision, _sweep

const SEEDS  = [11, 23, 41, 59, 83]
const FLOORS = [0.70, 0.75, 0.80, 0.85]        # the reported recall-floor band (D35)
const HFLOOR = 0.80                            # the fixed ranking bar (D08/D35)
const MARGIN = 0.02                            # the seed-paired 95% CI half-width (power_check)
const TSTAR  = 2.776445                        # t_{0.975, df=4}; SEEDS is fixed at five

# (name, runs_dir, the metrics.csv 'cell'/dir prefix). The baseline is width.
const ANCHOR = ("width", RUNS2, "width")
const RUNGS  = [("attn2", RUNS3, "attn2"),
                ("gem",   RUNS3, "gem"),
                ("attn",  RUNS3, "attn")]

# One-sample t interval over the five seed values: mean +/- TSTAR*SE. df and TSTAR are
# fixed to the five seeds, so a different n is a mistake, not a re-parameterisation.
function tci(v::AbstractVector{<:Real})
    n = length(v)
    n == length(SEEDS) || error("tci expects $(length(SEEDS)) values, got $n")
    m = mean(v); se = std(v) / sqrt(n)
    return (mean = m, se = se, lo = m - TSTAR * se, hi = m + TSTAR * se)
end

# The decision rule on a seed-paired delta interval (PLAN): a lower bound above zero means
# the rung beat the baseline by more than the seed-paired CI; an upper bound below zero
# is a clear non-lift; anything straddling zero is a tie to escalate.
function verdict(ci)
    ci.lo > 0 && return :promote
    ci.hi < 0 && return :no_lift
    return :tie
end

score_path(runs_dir, prefix, seed) =
    joinpath(runs_dir, "$(prefix)_seed$(seed)", "scores_dev.csv")

# Descending-threshold ROC sweep -> (fpr, tpr), the curve src/metrics.jl does not carry
# (roc_auc is the rank-based Mann-Whitney statistic, with no threshold sweep). Same tie
# handling as the PR _sweep there: equal scores collapse to one threshold, so ties
# inflate neither axis. Endpoints are pinned at (0,0) and (1,1).
function roc_points(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer})
    p = sortperm(scores; rev = true)
    pos = count(==(1), labels); neg = length(labels) - pos
    (pos == 0 || neg == 0) && error("roc_points needs both classes present")
    fpr = [0.0]; tpr = [0.0]
    tp = 0; fp = 0; n = length(scores); i = 1
    while i <= n
        j = i; s = scores[p[i]]
        while j < n && scores[p[j + 1]] == s
            j += 1
        end
        for k in i:j
            labels[p[k]] == 1 ? (tp += 1) : (fp += 1)
        end
        push!(tpr, tp / pos); push!(fpr, fp / neg)
        i = j + 1
    end
    return (; fpr, tpr)
end

# All five seeds' dev scores for one model, concatenated - the representative pool for
# the curve and histogram views. The caller has already established the model is complete.
function pooled_scores(runs_dir, prefix)
    sc = Float64[]; lb = Int[]
    for s in SEEDS
        df = CSV.read(score_path(runs_dir, prefix, s), DataFrame)
        append!(sc, Float64.(df.score)); append!(lb, Int.(df.label))
    end
    return sc, lb
end

# Recompute the band, AUC and AP for one model across the seeds, straight off the raw dev
# scores, and pool the scores for the curve/histogram views. The recomputed 0.80
# precision is cross-checked against the run's recorded op_precision (the scores<->metrics
# join guard).
function read_model(runs_dir, prefix; require = true)
    present = [s for s in SEEDS if isfile(score_path(runs_dir, prefix, s))]
    if length(present) < length(SEEDS)
        require && error("$prefix incomplete: $(length(present))/$(length(SEEDS)) seeds present")
        return nothing
    end
    recorded = recorded_op_precision(runs_dir, prefix)
    band = Dict(f => Float64[] for f in FLOORS)
    auc  = Float64[]; ap = Float64[]
    for s in SEEDS
        df = CSV.read(score_path(runs_dir, prefix, s), DataFrame)
        labels = Int.(df.label); scores = Float64.(df.score)
        for f in FLOORS
            push!(band[f], precision_at_recall(scores, labels; floor = f).precision)
        end
        push!(auc, roc_auc(scores, labels))
        push!(ap, average_precision(scores, labels))
        if haskey(recorded, s)
            abs(band[HFLOOR][end] - recorded[s]) < 1e-3 ||
                error("$prefix seed $s: recomputed p@$(HFLOOR) $(band[HFLOOR][end]) " *
                      "!= recorded op_precision $(recorded[s]) - scores/metrics join")
        end
    end
    sc, lb = pooled_scores(runs_dir, prefix)
    return (band = band, auc = auc, ap = ap, scores = sc, labels = lb)
end

# op_precision per seed from a runs dir's metrics.csv, for this model's rows. Empty if
# the file is absent - the cross-check is then simply skipped, not an error.
function recorded_op_precision(runs_dir, prefix)
    out = Dict{Int,Float64}()
    path = joinpath(runs_dir, "metrics.csv")
    isfile(path) || return out
    m = CSV.read(path, DataFrame)
    dev = m[(m.split .== "dev") .& (string.(m.cell) .== prefix), :]
    for r in eachrow(dev)
        out[r.seed] = r.op_precision
    end
    return out
end

function parse_args(args)
    outdir = joinpath(ITER3, "results")
    allow_partial = false
    i = 1
    while i <= length(args)
        a = args[i]
        if     a == "--outdir"; outdir = args[i + 1]; i += 2
        elseif a == "--allow-partial"; allow_partial = true; i += 1
        else error("unknown argument: $a")
        end
    end
    return outdir, allow_partial
end

# Band + seed-paired contrast panel, as in iteration-2's ladder figure.
function make_figure(models, contrasts, path_base)
    fig = Figure(size = (1040, 440))

    ax1 = Axis(fig[1, 1]; xlabel = "recall floor", ylabel = "precision",
               title = "precision across the recall-floor band (dev, operational prior)",
               xticks = FLOORS)
    for (name, m) in models
        ys = [mean(m.band[f]) for f in FLOORS]
        hs = [tci(m.band[f]).hi - mean(m.band[f]) for f in FLOORS]
        lines!(ax1, FLOORS, ys; label = name)
        errorbars!(ax1, FLOORS, ys, hs; whiskerwidth = 8)
        scatter!(ax1, FLOORS, ys; markersize = 9)
    end
    axislegend(ax1; position = :lb, framevisible = true)

    ax2 = Axis(fig[1, 2]; xlabel = "delta precision @ recall $(HFLOOR) vs width",
               ylabel = "", title = "seed-paired contrast (95% CI)",
               yticks = (1:length(contrasts), [c.rung for c in contrasts]))
    vlines!(ax2, [0.0]; color = :black, linewidth = 0.8)
    vlines!(ax2, [MARGIN]; color = (:gray60, 0.9), linestyle = :dash)
    ys = collect(1:length(contrasts))
    ms = [c.mean for c in contrasts]
    hs = [c.hi - c.mean for c in contrasts]
    errorbars!(ax2, ms, ys, hs; direction = :x, whiskerwidth = 10)
    scatter!(ax2, ms, ys; markersize = 12)
    ylims!(ax2, 0.4, length(contrasts) + 0.6)

    save(path_base * ".pdf", fig)
    save(path_base * ".png", fig; px_per_unit = 2)
    return nothing
end

# PR curves, pooled across seeds - the same descending-threshold sweep average_precision
# integrates, so the plotted curve and the AP column agree by construction.
function pr_figure(models, path_base)
    fig = Figure(size = (560, 480))
    ax = Axis(fig[1, 1]; xlabel = "recall", ylabel = "precision",
              title = "dev PR curves (pooled seeds, operational prior)")
    for (name, m) in models
        s = _sweep(m.scores, m.labels)
        lines!(ax, s.rec, s.prec; label = name)
    end
    vlines!(ax, [HFLOOR]; color = (:gray60, 0.9), linestyle = :dash)
    axislegend(ax; position = :lb, framevisible = true)
    Label(fig[2, 1], "dev negatives are the verified pool, not a live-stream sample (critique #4)";
          fontsize = 9, color = :gray40, tellwidth = false)
    save(path_base * ".pdf", fig)
    save(path_base * ".png", fig; px_per_unit = 2)
    return nothing
end

# ROC curves, pooled across seeds.
function roc_figure(models, path_base)
    fig = Figure(size = (560, 480))
    ax = Axis(fig[1, 1]; xlabel = "false positive rate", ylabel = "true positive rate",
              title = "dev ROC curves (pooled seeds)")
    for (name, m) in models
        r = roc_points(m.scores, m.labels)
        lines!(ax, r.fpr, r.tpr; label = name)
    end
    lines!(ax, [0.0, 1.0], [0.0, 1.0]; color = (:gray60, 0.8), linestyle = :dash)
    axislegend(ax; position = :rb, framevisible = true)
    save(path_base * ".pdf", fig)
    save(path_base * ".png", fig; px_per_unit = 2)
    return nothing
end

# Per-model positive/negative score distributions, pooled across seeds. Densities are
# normalised per class so the heavily outnumbered positives stay legible against the
# negatives - the shapes compare, not the counts.
function hist_figure(models, path_base)
    n = length(models); ncol = 2; nrow = cld(n, ncol)
    fig = Figure(size = (520 * ncol, 300 * nrow))
    for (idx, (name, m)) in enumerate(models)
        r = cld(idx, ncol); c = ((idx - 1) % ncol) + 1
        ax = Axis(fig[r, c]; xlabel = "score", ylabel = "density", title = name,
                  limits = ((0, 1), nothing))
        neg = m.scores[m.labels .== 0]
        pos = m.scores[m.labels .== 1]
        hist!(ax, neg; bins = 40, normalization = :pdf, color = (:steelblue, 0.55), label = "negative")
        hist!(ax, pos; bins = 40, normalization = :pdf, color = (:crimson, 0.55), label = "positive")
        idx == 1 && axislegend(ax; position = :ct, framevisible = true)
    end
    Label(fig[nrow + 1, 1:ncol],
          "pooled dev scores; densities normalised per class so shapes compare. " *
          "Dev negatives are the verified pool, not a live-stream sample (critique #4).";
          fontsize = 9, color = :gray40, tellwidth = false)
    save(path_base * ".pdf", fig)
    save(path_base * ".png", fig; px_per_unit = 2)
    return nothing
end

function main()
    outdir, allow_partial = parse_args(ARGS)
    figdir = joinpath(outdir, "figures"); mkpath(figdir)

    anchor = read_model(ANCHOR[2], ANCHOR[3]; require = true)
    models = [("width", anchor)]
    for (name, rd, pfx) in RUNGS
        m = read_model(rd, pfx; require = !allow_partial)
        m === nothing ? (@warn "skipping incomplete head" head = name) : push!(models, (name, m))
    end

    # seed-paired delta at the ranking floor, each head against width
    contrasts = NamedTuple[]
    for (name, m) in models
        name == "width" && continue
        d  = m.band[HFLOOR] .- anchor.band[HFLOOR]
        ci = tci(d)
        push!(contrasts, (rung = name, mean = ci.mean, lo = ci.lo, hi = ci.hi,
                          se = ci.se, verdict = verdict(ci)))
    end

    # within-ladder marginal: attn2 - attn, when both heads are present
    mdict = Dict(models)
    marginal = nothing
    if haskey(mdict, "attn2") && haskey(mdict, "attn")
        d = mdict["attn2"].band[HFLOOR] .- mdict["attn"].band[HFLOOR]
        ci = tci(d)
        marginal = (pair = "attn2 - attn", mean = ci.mean, lo = ci.lo, hi = ci.hi,
                    se = ci.se, verdict = verdict(ci))
    end

    make_figure(models, contrasts, joinpath(figdir, "ladder"))
    pr_figure(models, joinpath(figdir, "pr_curves"))
    roc_figure(models, joinpath(figdir, "roc_curves"))
    hist_figure(models, joinpath(figdir, "score_hist"))

    # ---- outputs ----
    band_rows = NamedTuple[]
    for (name, m) in models, f in FLOORS, (i, s) in enumerate(SEEDS)
        push!(band_rows, (model = name, seed = s, recall_floor = f,
                          precision = m.band[f][i]))
    end
    CSV.write(joinpath(outdir, "head_ladder_band.csv"), DataFrame(band_rows))
    CSV.write(joinpath(outdir, "head_ladder_contrasts.csv"), DataFrame(contrasts))

    summary = (
        provenance = (baseline = "iteration-2 width m=2 (D39/D42)", pin = PIN,
                      generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
                      margin = MARGIN, tstar = TSTAR, seeds = SEEDS),
        models = [(name = name,
                   p80 = tci(m.band[HFLOOR]),
                   auc = mean(m.auc),
                   ap  = mean(m.ap),
                   band = Dict(string(f) => mean(m.band[f]) for f in FLOORS))
                  for (name, m) in models],
        contrasts = contrasts,
        marginal = marginal,
    )
    open(joinpath(outdir, "head_ladder.json"), "w") do io
        JSON3.pretty(io, summary)
    end

    write_md(joinpath(outdir, "head_ladder_summary.md"), models, contrasts, marginal)

    println("\nhead ladder (dev, operational prior, recall $(HFLOOR)):")
    for (name, m) in models
        c = tci(m.band[HFLOOR])
        @printf("  %-7s p@%.2f %.4f [%.4f, %.4f]  AUC %.4f  AP %.4f\n",
                name, HFLOOR, c.mean, c.lo, c.hi, mean(m.auc), mean(m.ap))
    end
    for c in contrasts
        @printf("  %-7s delta %+.4f [%+.4f, %+.4f]  %s\n", c.rung, c.mean, c.lo, c.hi, c.verdict)
    end
    marginal === nothing ||
        @printf("  marginal %s delta %+.4f [%+.4f, %+.4f]  %s\n",
                marginal.pair, marginal.mean, marginal.lo, marginal.hi, marginal.verdict)
end

function write_md(path, models, contrasts, marginal)
    open(path, "w") do io
        println(io, "# Aggregation-head ladder (AH2)\n")
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) * ",
                    "dev split, operational prior * baseline = iteration-2 width m=2 (D39/D42) * ",
                    "manifest pin `$PIN`. Five seeds; CIs are 95% one-sample t (df 4). ",
                    "Promotion margin $(MARGIN) (seed-paired 95% CI half-width, power_check).\n")

        println(io, "## Per-model precision band (mean)\n")
        println(io, "| model | p@0.70 | p@0.75 | p@0.80 (95% CI) | p@0.85 | AUC | AP |")
        println(io, "|---|---|---|---|---|---|---|")
        for (name, m) in models
            c80 = tci(m.band[0.80])
            @printf(io, "| %s | %.4f | %.4f | %.4f [%.4f, %.4f] | %.4f | %.4f | %.4f |\n",
                    name, mean(m.band[0.70]), mean(m.band[0.75]),
                    c80.mean, c80.lo, c80.hi, mean(m.band[0.85]), mean(m.auc), mean(m.ap))
        end

        println(io, "\n## Seed-paired contrasts vs width (precision @ recall 0.80)\n")
        println(io, "| head | delta mean | 95% CI | verdict |")
        println(io, "|---|---|---|---|")
        for c in contrasts
            @printf(io, "| %s | %+.4f | [%+.4f, %+.4f] | %s |\n",
                    c.rung, c.mean, c.lo, c.hi, c.verdict)
        end

        if marginal !== nothing
            println(io, "\n## Within-ladder marginal (precision @ recall 0.80)\n")
            println(io, "| pair | delta mean | 95% CI | verdict |")
            println(io, "|---|---|---|---|")
            @printf(io, "| %s | %+.4f | [%+.4f, %+.4f] | %s |\n",
                    marginal.pair, marginal.mean, marginal.lo, marginal.hi, marginal.verdict)
        end

        promoted = [c.rung for c in contrasts if c.verdict === :promote]
        ties     = [c.rung for c in contrasts if c.verdict === :tie]
        println(io, "\n## Read\n")
        if isempty(contrasts)
            println(io, "No head complete yet.")
        elseif !isempty(promoted)
            best = contrasts[argmax([c.mean for c in contrasts])]
            @printf(io, "Clears the margin: %s. Strongest is **%s** (delta %+.4f vs width). ",
                    join(promoted, ", "), best.rung, best.mean)
            println(io, "The aggregation mechanism lifts precision at the recall floor over width's ",
                        "global-average pool - the metric that carries the decision; AUC and AP concur ",
                        "but do not decide it. The single lockbox read (D32/AH4) lands on the ",
                        "strongest model, consent-gated.")
        elseif !isempty(ties)
            println(io, "No head clears the margin; $(join(ties, ", ")) tie - escalate to nine seeds ",
                        "or decide on a secondary axis (parameters, latency, simplicity). If the heads ",
                        "all tie width, aggregation is not the missing ingredient and width may sit near ",
                        "the data/architecture ceiling below 0.90 (PLAN critique #6) - an honest null, ",
                        "not a dead end.")
        else
            println(io, "No head beats width; every contrast is below zero. Aggregation does not move ",
                        "the metric at this operating point - width stands as the promoted model.")
        end

        println(io, "\n## Caveat\n")
        println(io, "Dev negatives are the verified pool, not a live-stream sample (PLAN critique #4): ",
                    "the score distributions and PR/ROC curves describe the validator-burden ",
                    "population, not the operational error mix. The confuser-negative read (AH3) is the ",
                    "targeted follow-up on the banded look-alikes the mechanism is meant to suppress.")
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
