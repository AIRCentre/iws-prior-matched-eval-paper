#!/usr/bin/env julia
# confuser_read.jl - AH3 read (iws-12, D42/D37). Scores the promoted gem against the width
# baseline on the frozen confuser set (build_confuser_set.jl), asking the question the
# aggregation lever exists to answer: does pooling toward the peak (the learned GeM
# exponent ~4.9) suppress the banded look-alikes global-average pooling fired on? Two reads:
#
#   demonstrated - the four footprint serials. Site A's three 152.84E passes are the
#     persistent firing confuser; site B's single 153.07E pass is a same-class look-alike the
#     model already keeps under threshold, so it reads as a within-class control. Per serial:
#     mean dev score and how many of the five seeds each model fires on at its own recall-0.80
#     operating point.
#   irreducible core - the 40 dev negatives every factorial cell fired on at every seed. How
#     many does each model still fire (persistently, all five seeds), and how many of width's
#     persistent core does gem clear. This is interpretability, NOT a promotion gate: the core
#     is defined from earlier models' errors, so gem clearing it partly restates gem's overall
#     gain (PLAN critique #7). It also feeds the precision-ceiling read (the residual gem core).
#
# Carried throughout: dev negatives are the verified pool, not a live-stream sample (critique
# #4), and the footprint sites carry single-expert labels (confuser_sites.md) - both reads are
# read with that in mind. Dev only, CPU, no GPU; scores are read off disk, nothing re-run.
#
#   julia --project=<iter3 analysis> confuser_read.jl [--outdir DIR]

using CSV, DataFrames, CairoMakie, JSON3, Statistics, Dates, Printf

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
const EXP2 = joinpath(ROOT, "experiments", "2026-07_architecture")
const PIN  = "20260621T120557Z"

const SETCSV  = joinpath(EXP3, "results", "confuser_set_$(PIN).csv")
const GEMRUNS = joinpath(EXP3, "results", "runs")          # gem (this iteration)
const WIDRUNS = joinpath(EXP2, "results", "runs")          # width m=2 baseline (D39)
const SEEDS   = [11, 23, 41, 59, 83]

# per-seed recall-0.80 threshold and per-seed (serial -> score) for one model
function load_model(runs_dir, prefix)
    metrics = CSV.read(joinpath(runs_dir, "metrics.csv"), DataFrame)
    dev = metrics[(metrics.split .== "dev") .& (string.(metrics.cell) .== prefix), :]
    nrow(dev) == length(SEEDS) || error("$prefix: expected $(length(SEEDS)) dev rows, got $(nrow(dev))")
    thr = Dict(r.seed => Float64(r.threshold) for r in eachrow(dev))
    scores = Dict{Int,Dict{Int,Float64}}()
    for s in SEEDS
        df = CSV.read(joinpath(runs_dir, "$(prefix)_seed$(s)", "scores_dev.csv"), DataFrame)
        scores[s] = Dict(Int(r.serial_id) => Float64(r.score) for r in eachrow(df))
    end
    return thr, scores
end

# mean score across seeds and the number of seeds the model fires on (score >= that seed's
# operating threshold), per serial
function per_serial(serials, thr, scores)
    out = Dict{Int,@NamedTuple{mean::Float64, fires::Int}}()
    for sid in serials
        for s in SEEDS
            haskey(scores[s], sid) || error("serial $sid absent from seed $s scores")
        end
        sc = [scores[s][sid] for s in SEEDS]
        fc = count(s -> scores[s][sid] >= thr[s], SEEDS)
        out[sid] = (mean = mean(sc), fires = fc)
    end
    return out
end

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

    set = CSV.read(SETCSV, DataFrame)
    foot = set[set.in_footprint, :]
    core_ser = sort(Int.(set[set.in_core, :serial_id]))
    all_ser  = sort(Int.(set.serial_id))

    gthr, gsc = load_model(GEMRUNS, "gem")
    wthr, wsc = load_model(WIDRUNS, "width")
    gem = per_serial(all_ser, gthr, gsc)
    wid = per_serial(all_ser, wthr, wsc)

    # --- demonstrated: the four footprint serials, site A then site B ---
    foot_sorted = sort(collect(eachrow(foot)), by = r -> (r.footprint_site, r.serial_id))
    demo = [(serial = Int(r.serial_id), site = r.footprint_site, in_core = r.in_core,
             w_mean = wid[Int(r.serial_id)].mean, w_fires = wid[Int(r.serial_id)].fires,
             g_mean = gem[Int(r.serial_id)].mean, g_fires = gem[Int(r.serial_id)].fires)
            for r in foot_sorted]

    # --- core: persistent (all-five-seed) firing per model, and what gem clears ---
    w_pers = [s for s in core_ser if wid[s].fires == 5]
    g_pers = [s for s in core_ser if gem[s].fires == 5]
    cleared = sort(collect(setdiff(Set(w_pers), Set(g_pers))))   # width-persistent, gem not
    residual = sort(collect(Set(g_pers)))                        # gem still persistent (ceiling input)
    # mean count fired across seeds (a softer read than all-five persistence)
    w_meanfired = mean(count(sid -> wsc[seed][sid] >= wthr[seed], core_ser) for seed in SEEDS)
    g_meanfired = mean(count(sid -> gsc[seed][sid] >= gthr[seed], core_ser) for seed in SEEDS)

    write_outputs(outdir, demo, core_ser, w_pers, g_pers, cleared, residual,
                  w_meanfired, g_meanfired, gthr, wthr)
    make_figure(joinpath(figdir, "confuser_suppression"), all_ser, foot, core_ser,
                gem, wid, gthr, wthr)

    @printf("\nconfuser read: footprint %d, core %d\n", nrow(foot), length(core_ser))
    println("demonstrated (site / serial / width mean,fires / gem mean,fires):")
    for d in demo
        @printf("  %-8s %8d   width %.4f %d/5   gem %.4f %d/5\n",
                d.site, d.serial, d.w_mean, d.w_fires, d.g_mean, d.g_fires)
    end
    @printf("core persistent (all 5 seeds): width %d/40, gem %d/40; gem clears %d of width's\n",
            length(w_pers), length(g_pers), length(cleared))
    @printf("core mean fired/seed: width %.1f, gem %.1f\n", w_meanfired, g_meanfired)
end

function write_outputs(outdir, demo, core_ser, w_pers, g_pers, cleared, residual,
                       w_meanfired, g_meanfired, gthr, wthr)
    summary = (pin = PIN, generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
               generator = "scripts/confuser_read.jl",
               gem_thresholds = gthr, width_thresholds = wthr,
               demonstrated = demo,
               core = (n = length(core_ser),
                       width_persistent = w_pers, gem_persistent = g_pers,
                       gem_cleared = cleared, gem_residual = residual,
                       width_mean_fired = w_meanfired, gem_mean_fired = g_meanfired))
    open(joinpath(outdir, "confuser_read.json"), "w") do io; JSON3.pretty(io, summary) end

    open(joinpath(outdir, "confuser_read.md"), "w") do io
        println(io, "# Confuser-negative read (AH3)\n")
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) * ",
                    "gem (this iteration) vs width m=2 baseline (D39) * frozen set ",
                    "`confuser_set_$(PIN).csv` * dev, each model at its own per-seed recall-0.80 ",
                    "operating point. Descriptive (where the gain lands), not a hypothesis test.\n")
        println(io, "## Demonstrated footprints (152.84E firing confuser, 153.07E control)\n")
        println(io, "| site | serial | in core | width mean | width fires | gem mean | gem fires |")
        println(io, "|---|---|---|---|---|---|---|")
        for d in demo
            @printf(io, "| %s | %d | %s | %.4f | %d/5 | %.4f | %d/5 |\n",
                    d.site, d.serial, d.in_core, d.w_mean, d.w_fires, d.g_mean, d.g_fires)
        end
        println(io, "\n## Irreducible core (40 scenes)\n")
        @printf(io, "- Persistent (fires all five seeds): width %d/40, gem %d/40.\n",
                length(w_pers), length(g_pers))
        @printf(io, "- gem clears %d of width's persistent core; gem's residual persistent core is %d.\n",
                length(cleared), length(g_pers))
        @printf(io, "- Mean scenes fired per seed: width %.1f, gem %.1f.\n", w_meanfired, g_meanfired)
        println(io, "\n## Caveats\n")
        println(io, "Dev negatives are the verified pool, not a live-stream sample (critique #4); ",
                    "the footprint sites carry single-expert labels (confuser_sites.md). The core read ",
                    "is interpretability, not a gate: the core is defined from the factorial cells' ",
                    "errors, so gem clearing it partly restates gem's overall precision gain (critique #7). ",
                    "gem's residual persistent core is the input to the precision-ceiling read.")
    end
    return nothing
end

# mean width score (x) vs mean gem score (y) per serial, thresholds marked. Points below the
# diagonal and left of/below gem's threshold are the suppression the lever is meant to show.
function make_figure(base, all_ser, foot, core_ser, gem, wid, gthr, wthr)
    gline = mean(values(gthr)); wline = mean(values(wthr))
    fa = Set(Int(r.serial_id) for r in eachrow(foot) if r.footprint_site == "152.84E")
    fb = Set(Int(r.serial_id) for r in eachrow(foot) if r.footprint_site == "153.07E")
    grp(s) = s in fa ? :siteA : s in fb ? :siteB : :core
    cols = Dict(:siteA => :crimson, :siteB => :gold, :core => (:steelblue, 0.55))

    fig = Figure(size = (560, 540))
    ax = Axis(fig[1, 1]; xlabel = "width mean dev score", ylabel = "gem mean dev score",
              title = "Confuser-set scores: gem vs width (mean over seeds)",
              limits = (0, 1, 0, 1))
    lines!(ax, [0, 1], [0, 1]; color = (:gray60, 0.8), linestyle = :dash)
    hlines!(ax, [gline]; color = (:gray50, 0.7), linestyle = :dot)
    vlines!(ax, [wline]; color = (:gray50, 0.7), linestyle = :dot)
    for (g, lab) in ((:core, "core"), (:siteB, "153.07E control"), (:siteA, "152.84E confuser"))
        pts = [s for s in all_ser if grp(s) == g]
        isempty(pts) && continue
        scatter!(ax, [wid[s].mean for s in pts], [gem[s].mean for s in pts];
                 color = cols[g], markersize = g == :core ? 7 : 12,
                 marker = g == :siteA ? :star5 : :circle, label = lab,
                 strokecolor = :black, strokewidth = g == :core ? 0 : 0.5)
    end
    axislegend(ax; position = :rt, framevisible = true)
    Label(fig[2, 1], "dev negatives are the verified pool (critique #4); dotted lines are mean operating thresholds";
          fontsize = 9, color = :gray40, tellwidth = false)
    save(base * ".pdf", fig)
    save(base * ".png", fig; px_per_unit = 2)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
