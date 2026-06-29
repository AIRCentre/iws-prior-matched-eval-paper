#!/usr/bin/env julia
# ceiling_read.jl - AH3b precision-ceiling read (iws-12, follow-on to AH3 / D44). gem cleared
# 28 of the factorial-irreducible 40-core and peaks at precision@recall-0.80 ~0.924 / max dev
# F1 ~0.878 - short of the F1 0.90 interim bar and the F1 0.95 destination (GOALS). Before the
# timing call (pull another model lever now, or bank gem and feed the proven variety lever with
# more data), this asks: of gem's false positives, how many are an irreducible floor, and what
# precision/F1 ceiling does that floor impose?
#
# A single floor definition would be arbitrary, so the ceiling is reported as a SPECTRUM over
# the irreducibility criterion - the same sensitivity-grid discipline D29 used for total_steps,
# where the sensitivity is the finding, not a liability. Strictest floor: the 12 residual scenes
# gem still fires on across all five seeds that also sit in the factorial 40-core
# (confuser_read.json). Then all negatives firing in >=5, >=4, >=3, >=2, >=1 seeds at each seed's
# recall-0.80 operating point. Then the full negative set, which recovers gem's actual curve.
# For each floor S the ceiling is exact, not an analytic approximation: re-sweep the dev set
# reduced to (all positives + S) - assume every negative outside S is perfectly rejected - and
# read precision@recall-0.80 and max F1 off that curve. Where the ceiling crosses F1 0.95 says
# how much of the FP mass would have to be reducible for the destination to be reachable on this
# data and this architecture.
#
# Bound, not verdict. Dev negatives are the verified pool, harder than the live stream (critique
# #4), so a dev ceiling understates the operational one; the 40-core is defined from the
# factorial cells' errors, so this is interpretability, not a promotion gate (critique #7);
# footprint labels are single-expert. Dev only, CPU, scores off disk - nothing re-run.
#
#   julia --project=<iter3 analysis> ceiling_read.jl [--outdir DIR]

using CSV, DataFrames, JSON3, Statistics, CairoMakie, Dates, Printf

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
const PIN  = "20260621T120557Z"
const RUNS = joinpath(EXP3, "results", "runs")
const CONFUSER = joinpath(EXP3, "results", "confuser_read.json")
const SEEDS  = [11, 23, 41, 59, 83]
const NPOS   = 865          # dev positives (D24); asserted against the loaded scores
const FLOOR  = 0.80         # ranking operating point (D08/D35), and the recall at which firing is defined
const F1GOAL = 0.95         # the destination (GOALS)

include(joinpath(ROOT, "src", "metrics.jl"))   # _sweep, precision_at_recall

# ---- inputs -------------------------------------------------------------------

# per seed: the positive score vector, and a (serial -> score) map for the negatives
function load_scores()
    pos = Dict{Int,Vector{Float64}}()
    neg = Dict{Int,Dict{Int,Float64}}()
    for s in SEEDS
        df = CSV.read(joinpath(RUNS, "gem_seed$(s)", "scores_dev.csv"), DataFrame)
        pos[s] = Float64.(df.score[df.label .== 1])
        length(pos[s]) == NPOS || error("seed $s: $(length(pos[s])) positives, expected $NPOS")
        negrows = df[df.label .== 0, :]
        neg[s] = Dict(Int(r.serial_id) => Float64(r.score) for r in eachrow(negrows))
    end
    return pos, neg
end

# the per-seed recall-0.80 thresholds and the 12 residual core, both off the AH3 artefact, so
# firing here is identical to the read that produced the residual set
function load_confuser()
    j = JSON3.read(read(CONFUSER, String))
    thr = Dict(parse(Int, String(k)) => Float64(v) for (k, v) in pairs(j.gem_thresholds))
    core12 = sort(collect(Int, j.core.gem_residual))
    return thr, core12
end

# ---- floor sets ---------------------------------------------------------------

# how many of the five seeds each negative fires on at that seed's recall-0.80 threshold
function fire_counts(neg, thr)
    serials = sort(collect(keys(neg[SEEDS[1]])))
    for s in SEEDS, sid in serials
        haskey(neg[s], sid) || error("negative $sid absent from seed $s scores")
    end
    return Dict(sid => count(s -> neg[s][sid] >= thr[s], SEEDS) for sid in serials)
end

floor_set(fc, k) = sort([sid for (sid, c) in fc if c >= k])

# ---- ceiling for one floor set ------------------------------------------------

# re-sweep the dev set reduced to (all positives + the floor negatives) for one seed: every
# negative outside the floor is taken as perfectly rejected. Exact and recall-aware - a floor
# negative only counts as an FP at thresholds at or below its own score.
function ceiling_seed(pos_s, neg_s, floor_serials)
    scores = vcat(pos_s, [neg_s[sid] for sid in floor_serials])
    labels = vcat(fill(1, length(pos_s)), fill(0, length(floor_serials)))
    sw = _sweep(scores, labels)
    f1 = [(p + r) > 0 ? 2p * r / (p + r) : 0.0 for (p, r) in zip(sw.prec, sw.rec)]
    k = argmax(f1)
    pr = precision_at_recall(scores, labels; floor = FLOOR)
    return (p_at_floor = pr.precision, max_f1 = f1[k], rec_at_max_f1 = sw.rec[k],
            reaches_095 = any(>=(F1GOAL), f1))
end

# mean/sd across seeds; reaches_095 is conservative - true only if every seed's ceiling hits it
function ceiling_floor(pos, neg, floor_serials)
    rows = [ceiling_seed(pos[s], neg[s], floor_serials) for s in SEEDS]
    agg(f) = (mean = mean(f.(rows)), sd = std(f.(rows)))
    return (n = length(floor_serials),
            p_at_floor = agg(r -> r.p_at_floor),
            max_f1 = agg(r -> r.max_f1),
            rec_at_max_f1 = agg(r -> r.rec_at_max_f1),
            reaches_095 = all(r -> r.reaches_095, rows))
end

# ---- the reducible/irreducible structure of the FP mass -----------------------

function fp_structure(neg, thr, fc)
    per_seed = [count(sid -> neg[s][sid] >= thr[s], keys(neg[s])) for s in SEEDS]
    hist = [count(==(j), values(fc)) for j in 0:5]   # negatives firing in exactly j seeds
    return per_seed, hist
end

# ---- run ----------------------------------------------------------------------

function parse_args(args)
    outdir = joinpath(EXP3, "results")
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

    pos, neg = load_scores()
    thr, core12 = load_confuser()
    fc = fire_counts(neg, thr)

    # the 12 residual must be a subset of the 5/5 firers, or the threshold source has drifted
    issubset(Set(core12), Set(floor_set(fc, 5))) ||
        error("core12 not contained in the 5/5-firing set - threshold source disagrees with AH3")

    allneg = sort(collect(keys(neg[SEEDS[1]])))
    floors = [("core12 (factorial + 5/5)", core12),
              ("fires >=5/5",              floor_set(fc, 5)),
              ("fires >=4/5",              floor_set(fc, 4)),
              ("fires >=3/5",              floor_set(fc, 3)),
              ("fires >=2/5",              floor_set(fc, 2)),
              ("fires >=1/5",              floor_set(fc, 1)),
              ("all negatives (gem actual)", allneg)]
    spectrum = [merge((label = lab,), ceiling_floor(pos, neg, S)) for (lab, S) in floors]

    per_seed_fp, hist = fp_structure(neg, thr, fc)

    write_outputs(outdir, spectrum, per_seed_fp, hist)
    make_figure(joinpath(figdir, "precision_ceiling"), spectrum, hist)

    println("\nprecision-ceiling spectrum (mean over 5 seeds):")
    for r in spectrum
        @printf("  %-28s n=%6d  P@0.80 %.3f  maxF1 %.3f (rec %.3f)  F1>=0.95 %s\n",
                r.label, r.n, r.p_at_floor.mean, r.max_f1.mean, r.rec_at_max_f1.mean,
                r.reaches_095 ? "yes" : "no")
    end
    @printf("FP per seed at recall 0.80: mean %.1f, range %d-%d\n",
            mean(per_seed_fp), minimum(per_seed_fp), maximum(per_seed_fp))
    @printf("negatives firing in exactly 0..5 seeds: %s\n", hist)
end

function write_outputs(outdir, spectrum, per_seed_fp, hist)
    out = (pin = PIN, generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
           generator = "scripts/ceiling_read.jl", npos = NPOS, recall_floor = FLOOR,
           f1_goal = F1GOAL, spectrum = spectrum,
           fp_per_seed = (mean = mean(per_seed_fp), min = minimum(per_seed_fp),
                          max = maximum(per_seed_fp), values = per_seed_fp),
           persistence_hist = (fires_0 = hist[1], fires_1 = hist[2], fires_2 = hist[3],
                               fires_3 = hist[4], fires_4 = hist[5], fires_5 = hist[6]))
    open(joinpath(outdir, "ceiling_read.json"), "w") do io; JSON3.pretty(io, out) end

    open(joinpath(outdir, "ceiling_read.md"), "w") do io
        println(io, "# Precision-ceiling read (AH3b)\n")
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) * ",
                    "gem dev scores off disk * frozen set `confuser_set_$(PIN).csv` (residual core ",
                    "from `confuser_read.json`). For each floor S the ceiling is the dev PR curve ",
                    "re-swept on (all positives + S), i.e. every negative outside S assumed ",
                    "perfectly rejected. Floors run strict to loose; the last row recovers gem's ",
                    "actual curve. Bound, not verdict.\n")
        println(io, "## Ceiling spectrum (mean over five seeds)\n")
        println(io, "| floor | n | ceiling P@recall-0.80 | ceiling max F1 | recall at max F1 | F1 >= 0.95 reachable |")
        println(io, "|---|---|---|---|---|---|")
        for r in spectrum
            @printf(io, "| %s | %d | %.3f | %.3f | %.3f | %s |\n",
                    r.label, r.n, r.p_at_floor.mean, r.max_f1.mean, r.rec_at_max_f1.mean,
                    r.reaches_095 ? "yes (all seeds)" : "no")
        end
        println(io, "\n## False-positive mass structure\n")
        @printf(io, "- FP per seed at recall 0.80: mean %.1f, range %d-%d.\n",
                mean(per_seed_fp), minimum(per_seed_fp), maximum(per_seed_fp))
        @printf(io, "- Negatives firing in exactly 0/1/2/3/4/5 seeds: %d / %d / %d / %d / %d / %d.\n",
                hist[1], hist[2], hist[3], hist[4], hist[5], hist[6])
        println(io, "\nThe split between the systematic tail (fires in most or all seeds - the same ",
                    "hard class the lever already worked on) and the seed-variable mass (fires in one ",
                    "or two seeds) is what says whether the headroom between the strict-floor ceiling ",
                    "and gem's actual curve is a stable target a further lever could take, or run-to-run ",
                    "noise no architecture removes systematically.\n")
        println(io, "## Caveats\n")
        println(io, "Dev negatives are the verified pool, not a live-stream sample (critique #4), so ",
                    "this ceiling runs conservative - the operational ceiling is at least this high. ",
                    "The 40-core is defined from the factorial cells' errors, so the strict floors are ",
                    "interpretability, not a promotion gate (critique #7); footprint labels are ",
                    "single-expert. A ceiling above F1 0.95 means the destination is reachable in ",
                    "principle on this data and architecture if the reducible FP mass is removed - it ",
                    "does not say a cheap lever exists to remove it.")
    end
    return nothing
end

# Two panels: the ceiling (max F1 and P@0.80) against floor size with the F1 0.95 line, so the
# crossing is read off directly; and the persistence histogram, the shape of the FP mass.
function make_figure(base, spectrum, hist)
    ns   = [r.n for r in spectrum]
    mf1  = [r.max_f1.mean for r in spectrum]
    pflr = [r.p_at_floor.mean for r in spectrum]

    fig = Figure(size = (820, 380))

    ax1 = Axis(fig[1, 1]; xlabel = "floor size (negatives treated as irreducible)",
               ylabel = "ceiling", xscale = log10,
               title = "Precision/F1 ceiling vs floor strictness",
               limits = (nothing, (0.7, 1.005)))
    scatterlines!(ax1, ns, mf1; color = :crimson, marker = :circle, label = "max F1")
    scatterlines!(ax1, ns, pflr; color = :steelblue, marker = :rect, label = "precision @ recall 0.80")
    hlines!(ax1, [F1GOAL]; color = (:gray40, 0.9), linestyle = :dash)
    text!(ax1, ns[1], F1GOAL + 0.004; text = "F1 = 0.95", fontsize = 10, color = :gray40, align = (:left, :bottom))
    text!(ax1, ns[1], mf1[1]; text = " core12", fontsize = 9, color = :crimson, align = (:left, :center))
    axislegend(ax1; position = :lb, framevisible = true)

    ax2 = Axis(fig[1, 2]; xlabel = "seeds fired on", ylabel = "negatives",
               title = "FP persistence (firing across seeds)", xticks = 0:5)
    barplot!(ax2, 0:5, hist; color = :steelblue)
    Label(fig[2, :], "dev negatives are the verified pool (critique #4); strict floors are interpretability, not a gate (critique #7)";
          fontsize = 9, color = :gray40, tellwidth = false)

    save(base * ".pdf", fig)
    save(base * ".png", fig; px_per_unit = 2)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
