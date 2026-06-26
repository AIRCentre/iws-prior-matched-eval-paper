#!/usr/bin/env julia
# compare_capacity_ladder.jl — A5b read (iteration-2, iws-11, D41). Consolidates the
# width capacity ladder. Dev only, CPU, no GPU: recomputes the band and AUC from each
# run's raw scores_dev.csv (the band is ours to defend, not a stored point), with the
# scores<->metrics op_precision join-guard.
#
# The chain is the whole capacity curve: anchor (m=1, iteration-1 cell D, not re-run,
# D38) -> width (m=2, from A5) -> width3 (m=3) -> width4 (m=4). Two contrasts: each rung
# vs the anchor (the promotion rule, D08/D35 — which rungs clear the bar at all), and
# each rung vs its PREDECESSOR (the marginal gain — the diminishing-returns trigger of
# the stopping rule, D41). The knee is the first rung whose marginal CI does not clear
# the margin; the rule says run one rung past it, then stop. Trigger 2 (overfitting
# onset, the train-dev gap) is a separate harness-env rescore, not here.
#
#   julia --project=<iter2 analysis> compare_capacity_ladder.jl [--allow-partial] [--outdir DIR]
#
# --allow-partial summarises whichever rungs are complete (5/5 seeds); the anchor and
# any earlier rung in the chain are always required complete, so the chain truncates at
# the first incomplete rung and the marginal chain stays contiguous.

using CSV, DataFrames, CairoMakie, JSON3, Statistics, Dates, Printf

const HERE  = @__DIR__
const ITER  = normpath(joinpath(HERE, ".."))
const ROOT  = normpath(joinpath(ITER, "..", ".."))
const RUNS2 = joinpath(ITER, "results", "runs")
const RUNS1 = normpath(joinpath(ITER, "..", "2026-06_prior-aware-retrain", "results", "runs"))
const PIN   = "20260621T120557Z"

include(joinpath(ROOT, "src", "metrics.jl"))   # precision_at_recall, roc_auc — pure Base

const SEEDS  = [11, 23, 41, 59, 83]
const FLOORS = [0.70, 0.75, 0.80, 0.85]
const HFLOOR = 0.80
const MARGIN = 0.02
const TSTAR  = 2.776445                          # t_{0.975, df=4}; SEEDS is fixed at five

# The capacity chain, ascending params (measured, test_models.jl). The anchor is cell D.
const CHAIN = [("anchor", RUNS1, "D",      34465),
               ("width",  RUNS2, "width",  131329),
               ("width3", RUNS2, "width3", 290657),
               ("width4", RUNS2, "width4", 512449)]
const DRAFT_PARAMS = 283329                      # the GMD draft net, reference only (D41)

function tci(v::AbstractVector{<:Real})
    n = length(v)
    n == length(SEEDS) || error("tci expects $(length(SEEDS)) values, got $n")
    m = mean(v); se = std(v) / sqrt(n)
    return (mean = m, se = se, lo = m - TSTAR * se, hi = m + TSTAR * se)
end

function verdict(ci)
    ci.lo > 0 && return :promote
    ci.hi < 0 && return :no_lift
    return :tie
end

# The first step whose marginal gain over its predecessor does not clear the margin
# (verdict not :promote) — the knee. nothing if every step is still climbing.
function find_knee(marginals)
    for m in marginals
        m.verdict === :promote || return m.to
    end
    return nothing
end

score_path(runs_dir, prefix, seed) =
    joinpath(runs_dir, "$(prefix)_seed$(seed)", "scores_dev.csv")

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

function read_model(runs_dir, prefix; require = true)
    present = [s for s in SEEDS if isfile(score_path(runs_dir, prefix, s))]
    if length(present) < length(SEEDS)
        require && error("$prefix incomplete: $(length(present))/$(length(SEEDS)) seeds present")
        return nothing
    end
    recorded = recorded_op_precision(runs_dir, prefix)
    band = Dict(f => Float64[] for f in FLOORS)
    auc  = Float64[]
    for s in SEEDS
        df = CSV.read(score_path(runs_dir, prefix, s), DataFrame)
        labels = Int.(df.label); scores = Float64.(df.score)
        for f in FLOORS
            push!(band[f], precision_at_recall(scores, labels; floor = f).precision)
        end
        push!(auc, roc_auc(scores, labels))
        if haskey(recorded, s)
            abs(band[HFLOOR][end] - recorded[s]) < 1e-3 ||
                error("$prefix seed $s: recomputed p@$(HFLOOR) $(band[HFLOOR][end]) " *
                      "!= recorded op_precision $(recorded[s]) — scores/metrics join")
        end
    end
    return (band = band, auc = auc)
end

function parse_args(args)
    outdir = joinpath(ITER, "results")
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

function make_figure(models, params, marginals, path_base)
    fig = Figure(size = (1500, 460))

    ax1 = Axis(fig[1, 1]; xlabel = "recall floor", ylabel = "precision",
               title = "precision band (dev, operational prior)", xticks = FLOORS)
    for (name, m) in models
        ys = [mean(m.band[f]) for f in FLOORS]
        hs = [tci(m.band[f]).hi - mean(m.band[f]) for f in FLOORS]
        lines!(ax1, FLOORS, ys; label = name)
        errorbars!(ax1, FLOORS, ys, hs; whiskerwidth = 8)
        scatter!(ax1, FLOORS, ys; markersize = 9)
    end
    axislegend(ax1; position = :lb, framevisible = true)

    ax2 = Axis(fig[1, 2]; xlabel = "parameters", ylabel = "precision @ recall $(HFLOOR)",
               title = "capacity curve", xscale = log10)
    xs = Float64.(params)
    ys = [mean(m.band[HFLOOR]) for (_, m) in models]
    hs = [tci(m.band[HFLOOR]).hi - mean(m.band[HFLOOR]) for (_, m) in models]
    vlines!(ax2, [Float64(DRAFT_PARAMS)]; color = (:gray60, 0.9), linestyle = :dash,
            label = "draft net (ref)")
    lines!(ax2, xs, ys)
    errorbars!(ax2, xs, ys, hs; whiskerwidth = 8)
    scatter!(ax2, xs, ys; markersize = 11)
    for ((name, _), x, y) in zip(models, xs, ys)
        text!(ax2, x, y; text = name, fontsize = 11, align = (:center, :bottom), offset = (0, 6))
    end
    axislegend(ax2; position = :lt, framevisible = true)

    ax3 = Axis(fig[1, 3]; xlabel = "Δ precision @ recall $(HFLOOR), marginal",
               title = "marginal gain, rung vs predecessor (95% CI)",
               yticks = (1:length(marginals), [m.to for m in marginals]))
    vlines!(ax3, [0.0]; color = :black, linewidth = 0.8)
    vlines!(ax3, [MARGIN]; color = (:gray60, 0.9), linestyle = :dash)
    yy = collect(1:length(marginals))
    mm = [m.mean for m in marginals]
    hh = [m.hi - m.mean for m in marginals]
    errorbars!(ax3, mm, yy, hh; direction = :x, whiskerwidth = 10)
    scatter!(ax3, mm, yy; markersize = 12)
    ylims!(ax3, 0.4, length(marginals) + 0.6)

    save(path_base * ".pdf", fig)
    save(path_base * ".png", fig; px_per_unit = 2)
    return nothing
end

function main()
    outdir, allow_partial = parse_args(ARGS)
    figdir = joinpath(outdir, "figures"); mkpath(figdir)

    models = Tuple{String,Any}[]
    params = Int[]
    for (name, rd, pfx, np) in CHAIN
        require = name == "anchor" ? true : !allow_partial
        m = read_model(rd, pfx; require = require)
        if m === nothing
            @warn "stopping chain at first incomplete rung" rung = name
            break
        end
        push!(models, (name, m)); push!(params, np)
    end
    length(models) >= 2 || error("need at least the anchor and one rung")

    anchor = models[1][2]
    anchor_contrasts = NamedTuple[]
    for (name, m) in models[2:end]
        ci = tci(m.band[HFLOOR] .- anchor.band[HFLOOR])
        push!(anchor_contrasts, (rung = name, mean = ci.mean, lo = ci.lo, hi = ci.hi,
                                 se = ci.se, verdict = verdict(ci)))
    end

    marginals = NamedTuple[]
    for i in 2:length(models)
        ci = tci(models[i][2].band[HFLOOR] .- models[i-1][2].band[HFLOOR])
        push!(marginals, (from = models[i-1][1], to = models[i][1],
                          mean = ci.mean, lo = ci.lo, hi = ci.hi, se = ci.se,
                          verdict = verdict(ci)))
    end

    make_figure(models, params, marginals, joinpath(figdir, "capacity_curve"))

    band_rows = NamedTuple[]
    for (name, m) in models, f in FLOORS, (i, s) in enumerate(SEEDS)
        push!(band_rows, (model = name, seed = s, recall_floor = f, precision = m.band[f][i]))
    end
    CSV.write(joinpath(outdir, "capacity_band.csv"), DataFrame(band_rows))

    contrast_rows = NamedTuple[]
    for c in anchor_contrasts
        push!(contrast_rows, (kind = "vs_anchor", from = "anchor", to = c.rung,
                              mean = c.mean, lo = c.lo, hi = c.hi, verdict = c.verdict))
    end
    for m in marginals
        push!(contrast_rows, (kind = "marginal", from = m.from, to = m.to,
                              mean = m.mean, lo = m.lo, hi = m.hi, verdict = m.verdict))
    end
    CSV.write(joinpath(outdir, "capacity_contrasts.csv"), DataFrame(contrast_rows))

    knee = find_knee(marginals)

    summary = (
        provenance = (anchor = "iteration-1 cell D (D38)", pin = PIN,
                      generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
                      margin = MARGIN, tstar = TSTAR, seeds = SEEDS, draft_params = DRAFT_PARAMS),
        models = [(name = name, params = np, p80 = tci(m.band[HFLOOR]), auc = mean(m.auc),
                   band = Dict(string(f) => mean(m.band[f]) for f in FLOORS))
                  for ((name, m), np) in zip(models, params)],
        anchor_contrasts = anchor_contrasts,
        marginals = marginals,
        knee = knee === nothing ? "none (still climbing)" : knee,
    )
    open(joinpath(outdir, "capacity.json"), "w") do io
        JSON3.pretty(io, summary)
    end

    write_md(joinpath(outdir, "capacity_summary.md"), models, params, anchor_contrasts, marginals, knee)

    println()
    println("capacity ladder (dev, operational prior, recall $(HFLOOR)):")
    for ((name, m), np) in zip(models, params)
        c = tci(m.band[HFLOOR])
        println(@sprintf("  %-8s params %-7d p@%.2f %.4f [%.4f, %.4f]  AUC %.4f",
                name, np, HFLOOR, c.mean, c.lo, c.hi, mean(m.auc)))
    end
    println("  marginal (rung vs predecessor):")
    for m in marginals
        println(@sprintf("    %-8s Δ %+.4f [%+.4f, %+.4f]  %s", m.to, m.mean, m.lo, m.hi, m.verdict))
    end
    println("  knee: ", knee === nothing ? "none yet (curve still climbing)" : knee)
end

function write_md(path, models, params, anchor_contrasts, marginals, knee)
    open(path, "w") do io
        println(io, "# Capacity ladder (A5b)")
        println(io)
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) · ",
                    "dev split, operational prior · anchor = iteration-1 cell D (D38) · ",
                    "manifest pin `$PIN`. Five seeds; CIs are 95% one-sample t (df 4). ",
                    "Margin $(MARGIN) (seed-paired 95% CI half-width, power_check). ",
                    "Draft net (reference, D41): $(DRAFT_PARAMS) params.")
        println(io)
        println(io, "## Per-model precision band (mean)")
        println(io)
        println(io, "| model | params | p@0.70 | p@0.75 | p@0.80 (95% CI) | p@0.85 | AUC |")
        println(io, "|---|---|---|---|---|---|---|")
        for ((name, m), np) in zip(models, params)
            c80 = tci(m.band[0.80])
            println(io, @sprintf("| %s | %d | %.4f | %.4f | %.4f [%.4f, %.4f] | %.4f | %.4f |",
                    name, np, mean(m.band[0.70]), mean(m.band[0.75]),
                    c80.mean, c80.lo, c80.hi, mean(m.band[0.85]), mean(m.auc)))
        end
        println(io)
        println(io, "## Promotion contrasts vs anchor (precision @ recall 0.80)")
        println(io)
        println(io, "| rung | Δ mean | 95% CI | verdict |")
        println(io, "|---|---|---|---|")
        for c in anchor_contrasts
            println(io, @sprintf("| %s | %+.4f | [%+.4f, %+.4f] | %s |", c.rung, c.mean, c.lo, c.hi, c.verdict))
        end
        println(io)
        println(io, "## Marginal contrasts, rung vs predecessor (the diminishing-returns read)")
        println(io)
        println(io, "| step | Δ mean | 95% CI | verdict |")
        println(io, "|---|---|---|---|")
        for m in marginals
            println(io, @sprintf("| %s → %s | %+.4f | [%+.4f, %+.4f] | %s |",
                    m.from, m.to, m.mean, m.lo, m.hi, m.verdict))
        end
        println(io)
        println(io, "## Read")
        println(io)
        promoted = [c.rung for c in anchor_contrasts if c.verdict === :promote]
        if isempty(promoted)
            println(io, "No rung clears the anchor margin at the operating point.")
        else
            best = anchor_contrasts[argmax([c.mean for c in anchor_contrasts])]
            println(io, @sprintf("Clears the anchor margin: %s. Strongest **%s** (Δ %+.4f vs anchor).",
                    join(promoted, ", "), best.rung, best.mean))
        end
        println(io)
        if knee === nothing
            println(io, "Marginal gain still clears the margin at every step — the curve is ",
                        "climbing, no knee yet. The rule continues: run the next rung (m=5).")
        else
            println(io, "Knee at **$knee**: the first step whose marginal gain does not clear the ",
                        "margin. The rule — one rung past the knee confirms the flattening, then stop. ",
                        "The promoted model is the strongest rung that cleared the anchor margin, not ",
                        "necessarily the largest.")
        end
        println(io)
        println(io, "Trigger 2 of the stopping rule (overfitting onset, the train–dev gap) is read ",
                    "separately from the checkpoint train-subsample rescore, not from this dev-only ",
                    "summary.")
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
