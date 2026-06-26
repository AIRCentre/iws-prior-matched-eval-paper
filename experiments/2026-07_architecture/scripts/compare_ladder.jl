#!/usr/bin/env julia
# compare_ladder.jl — A5 read (iteration-2, iws-11). Consolidates the candidate
# ladder against the anchor and applies the pre-registered decision rule. Dev only,
# CPU, no GPU: reads the per-run scores_dev.csv and recomputes everything from the raw
# scores, so the band is ours to defend rather than read off a single stored point.
#
# The anchor is iteration-1 cell D (not re-run, D38), read from the iteration-1 runs
# dir; the candidates are the three rungs in the iteration-2 runs dir. precision at the
# 0.80 floor is the ranking bar (D08/D35); the full {0.70, 0.75, 0.80, 0.85} band is
# the reported axis (D35). Each rung is contrasted against the anchor seed-paired — the
# pairing removes the shared data draw, leaving training stochasticity, which is the SE
# the promotion margin was sized against (power_check, ~0.02). The rule: beat the anchor
# by more than the seed-paired 95% CI, i.e. the paired-Δ CI lower bound clears zero;
# ties (CI straddling zero) escalate to nine seeds or a secondary axis (PLAN).
#
#   julia --project=<iter2 analysis> compare_ladder.jl [--allow-partial] [--outdir DIR]
#
# --allow-partial summarises whichever rungs are complete (5/5 seeds), for a peek while
# the run is still going; the anchor is always required complete.

using CSV, DataFrames, CairoMakie, JSON3, Statistics, Dates, Printf

const HERE  = @__DIR__
const ITER  = normpath(joinpath(HERE, ".."))                  # experiments/2026-07_architecture
const ROOT  = normpath(joinpath(ITER, "..", ".."))            # lab repo root
const RUNS2 = joinpath(ITER, "results", "runs")               # candidate runs (this iteration)
const RUNS1 = normpath(joinpath(ITER, "..", "2026-06_prior-aware-retrain", "results", "runs"))
const PIN   = "20260621T120557Z"

include(joinpath(ROOT, "src", "metrics.jl"))   # precision_at_recall, roc_auc — pure Base, no deps

const SEEDS  = [11, 23, 41, 59, 83]
const FLOORS = [0.70, 0.75, 0.80, 0.85]        # the reported recall-floor band (D35)
const HFLOOR = 0.80                            # the fixed ranking bar (D08/D35)
const MARGIN = 0.02                            # the seed-paired 95% CI half-width (power_check)
const TSTAR  = 2.776445                        # t_{0.975, df=4}; SEEDS is fixed at five

# (name, runs_dir, the metrics.csv 'cell'/dir prefix). The anchor is cell D.
const ANCHOR = ("anchor", RUNS1, "D")
const RUNGS  = [("dilated", RUNS2, "dilated"),
                ("width",   RUNS2, "width"),
                ("stride1", RUNS2, "stride1")]

# One-sample t interval over the five seed values: mean ± TSTAR·SE. df and TSTAR are
# fixed to the five seeds, so a different n is a mistake, not a re-parameterisation.
function tci(v::AbstractVector{<:Real})
    n = length(v)
    n == length(SEEDS) || error("tci expects $(length(SEEDS)) values, got $n")
    m = mean(v); se = std(v) / sqrt(n)
    return (mean = m, se = se, lo = m - TSTAR * se, hi = m + TSTAR * se)
end

# The decision rule on a seed-paired Δ interval (PLAN): a lower bound above zero means
# the rung beat the anchor by more than the seed-paired CI; an upper bound below zero is
# a clear non-lift; anything straddling zero is a tie to escalate.
function verdict(ci)
    ci.lo > 0 && return :promote
    ci.hi < 0 && return :no_lift
    return :tie
end

score_path(runs_dir, prefix, seed) =
    joinpath(runs_dir, "$(prefix)_seed$(seed)", "scores_dev.csv")

# Recompute the band and AUC for one model across the seeds, straight off the raw dev
# scores. The recomputed 0.80 precision is cross-checked against the run's recorded
# op_precision (the scores↔metrics join guard, the analogue of fp_core's FP wobble).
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

# op_precision per seed from a runs dir's metrics.csv, for this model's rows. Empty if
# the file is absent — the cross-check is then simply skipped, not an error.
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

    ax2 = Axis(fig[1, 2]; xlabel = "Δ precision @ recall $(HFLOOR) vs anchor",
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

function main()
    outdir, allow_partial = parse_args(ARGS)
    figdir = joinpath(outdir, "figures"); mkpath(figdir)

    anchor = read_model(ANCHOR[2], ANCHOR[3]; require = true)
    models = [("anchor", anchor)]
    for (name, rd, pfx) in RUNGS
        m = read_model(rd, pfx; require = !allow_partial)
        m === nothing ? (@warn "skipping incomplete rung" rung = name) : push!(models, (name, m))
    end

    # seed-paired Δ at the ranking floor, each rung against the anchor
    contrasts = NamedTuple[]
    for (name, m) in models
        name == "anchor" && continue
        d  = m.band[HFLOOR] .- anchor.band[HFLOOR]
        ci = tci(d)
        push!(contrasts, (rung = name, mean = ci.mean, lo = ci.lo, hi = ci.hi,
                          se = ci.se, verdict = verdict(ci)))
    end

    fig_base = joinpath(figdir, "ladder")
    make_figure(models, contrasts, fig_base)

    # ---- outputs ----
    band_rows = NamedTuple[]
    for (name, m) in models, f in FLOORS, (i, s) in enumerate(SEEDS)
        push!(band_rows, (model = name, seed = s, recall_floor = f,
                          precision = m.band[f][i]))
    end
    CSV.write(joinpath(outdir, "ladder_band.csv"), DataFrame(band_rows))
    CSV.write(joinpath(outdir, "ladder_contrasts.csv"), DataFrame(contrasts))

    summary = (
        provenance = (anchor = "iteration-1 cell D (D38)", pin = PIN,
                      generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
                      margin = MARGIN, tstar = TSTAR, seeds = SEEDS),
        models = [(name = name,
                   p80 = tci(m.band[HFLOOR]),
                   auc = mean(m.auc),
                   band = Dict(string(f) => mean(m.band[f]) for f in FLOORS))
                  for (name, m) in models],
        contrasts = contrasts,
    )
    open(joinpath(outdir, "ladder.json"), "w") do io
        JSON3.pretty(io, summary)
    end

    write_md(joinpath(outdir, "ladder_summary.md"), models, contrasts)

    println("\nladder (dev, operational prior, recall $(HFLOOR)):")
    for (name, m) in models
        c = tci(m.band[HFLOOR])
        @printf("  %-8s p@%.2f %.4f [%.4f, %.4f]  AUC %.4f\n",
                name, HFLOOR, c.mean, c.lo, c.hi, mean(m.auc))
    end
    for c in contrasts
        @printf("  %-8s Δ %+.4f [%+.4f, %+.4f]  %s\n", c.rung, c.mean, c.lo, c.hi, c.verdict)
    end
end

function write_md(path, models, contrasts)
    open(path, "w") do io
        println(io, "# Architecture ladder (A5)\n")
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) · ",
                    "dev split, operational prior · anchor = iteration-1 cell D (D38) · ",
                    "manifest pin `$PIN`. Five seeds; CIs are 95% one-sample t (df 4). ",
                    "Promotion margin $(MARGIN) (seed-paired 95% CI half-width, power_check).\n")

        println(io, "## Per-model precision band (mean)\n")
        println(io, "| model | p@0.70 | p@0.75 | p@0.80 (95% CI) | p@0.85 | AUC |")
        println(io, "|---|---|---|---|---|---|")
        for (name, m) in models
            c80 = tci(m.band[0.80])
            @printf(io, "| %s | %.4f | %.4f | %.4f [%.4f, %.4f] | %.4f | %.4f |\n",
                    name, mean(m.band[0.70]), mean(m.band[0.75]),
                    c80.mean, c80.lo, c80.hi, mean(m.band[0.85]), mean(m.auc))
        end

        println(io, "\n## Seed-paired contrasts vs anchor (precision @ recall 0.80)\n")
        println(io, "| rung | Δ mean | 95% CI | verdict |")
        println(io, "|---|---|---|---|")
        for c in contrasts
            @printf(io, "| %s | %+.4f | [%+.4f, %+.4f] | %s |\n",
                    c.rung, c.mean, c.lo, c.hi, c.verdict)
        end

        promoted = [c.rung for c in contrasts if c.verdict === :promote]
        ties     = [c.rung for c in contrasts if c.verdict === :tie]
        println(io, "\n## Read\n")
        if isempty(contrasts)
            println(io, "No candidate rung complete yet.")
        elseif !isempty(promoted)
            best   = contrasts[argmax([c.mean for c in contrasts])]
            others = [c for c in contrasts if c.verdict !== :promote]
            @printf(io, "Clears the margin: %s. Strongest is **%s** (Δ %+.4f). ",
                    join(promoted, ", "), best.rung, best.mean)
            print(io, "A rung beats the anchor, so the conditional capacity escalation does not fire.")
            if !isempty(others)
                tail = join([@sprintf("%s (Δ %+.4f, %s)", c.rung, c.mean, c.verdict) for c in others], "; ")
                print(io, " The other rungs are not contenders at the operating point: ", tail, ".")
            end
            println(io)
        elseif !isempty(ties)
            println(io, "No rung clears the margin; $(join(ties, ", ")) tie — escalate to nine ",
                        "seeds or decide on a secondary axis (parameters, latency). The conditional ",
                        "capacity escalation fires only if none beats the anchor by > $(MARGIN).")
        else
            println(io, "No rung beats the anchor; the conditional deeper-and-wider escalation is on ",
                        "the table (PLAN).")
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
