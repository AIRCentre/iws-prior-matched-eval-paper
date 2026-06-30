#!/usr/bin/env julia
# fn_core.jl - the cross-model false-negative core (iws-13 step 4, D45 (4) / D35). The
# systematic-miss estimate the operational operating point (step 6) is set against, so that the
# recall forgone above the floor is the recoverable (stochastic) kind and not a permanent blind
# spot. The mirror of the FP core (D37): there, the negatives every model fires on; here, the
# positives every model misses.
#
# "Systematic" is read on three nested axes, strict to loose, so the claim does not rest on one
# arbitrary cut (the sensitivity discipline ceiling_read used for the FP mass):
#
#   cross-seed         gem's own five seeds. A positive missed at all five of gem's recall-0.80
#                      operating points - the within-model (training-stochastic) read, and the
#                      load-bearing one, since gem is what deploys.
#   cross-architecture gem, width (m=2, D39), attn, attn2: the iteration-2/-3 heads on the cell-D
#                      recipe, different inductive biases. Persistent (all five seeds) by every
#                      one of them is a miss the architecture family cannot fix.
#   cross-recipe       the iteration-1 factorial cells A, C, D, E: the deployed 34k architecture
#                      on different training data (D is the deployed recipe). Persistent by every
#                      one is a miss the recipe sweep cannot fix.
#
# The headline FN core is the intersection - positives missed persistently across every seed,
# every architecture and every recipe: not the seed, not the head, not the data, the positive.
# This is the FN extension of how the FP 40-core was built (every factorial cell at every seed).
# All score files share the frozen dev split (pin 20260621T120557Z, 865 positives); a miss is
# defined exactly as the FP reads define a fire - score below that (model, seed)'s recall-0.80
# threshold - recomputed from the scores (recompute, not transcribe) and cross-checked against
# the committed metrics.csv inside load_family.
#
# Step-6 feed: for the deploy model (gem, the seed pinned in deploy_pin.json, and the five-seed
# mean) at each band recall {0.70, 0.75, 0.80, 0.85}, the forgone-positive set is split into
# systematic (FN-core member) and stochastic (not), as set counts - never a percentage assumed to
# transfer (D45 (4)). That is what step 6 reads to choose the point where the forgone recall is
# dominantly recoverable.
#
# Bound, not verdict - and the caveats run the OPPOSITE way to the FP ceiling:
#   - Population (the FN direction of the verified-pool caveat, critique #4). The dev positives are
#     the verified-unanimous positives, the clearer waves; the fainter, ambiguous true positives
#     are adjudicated inconclusive (the baseline handover counts 11,478 such verdicts) and never
#     enter this pool. So a dev-positive FN core UNDER-states the operational systematic-miss rate,
#     where the FP ceiling over-stated precision. That asymmetry is why the deployed model's ~4%
#     sub-0.5 floor (baseline handover sec 6) stays a corroborating prior, not the number.
#   - Recoverability. Production reprocessing is improving models on a growing archive, not
#     re-seeding one net; seed-persistence is the within-model proxy, cross-architecture/recipe
#     persistence the between-model proxy. "Systematic" is scoped to this model family and this
#     data, not "permanent" in any absolute sense.
#   - Circularity (critique #7). A core defined from gem and used to justify gem's own operating
#     point is the FP-core trap; the cross-architecture and cross-recipe axes are what break it -
#     a miss shared by models that never saw the same training data is not a gem quirk.
#   - Footprint and label provenance carry through as in AH3.
#
# Dev only, CPU, scores off disk - nothing re-run.
#
#   julia --project=<iter3 analysis> fn_core.jl [--outdir DIR]

using CSV, DataFrames, JSON3, Statistics, CairoMakie, Dates, Printf

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))
const ROOT = normpath(joinpath(EXP3, "..", ".."))
const EXP2 = joinpath(ROOT, "experiments", "2026-07_architecture")
const EXP1 = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")
const PIN  = "20260621T120557Z"
const SEEDS = [11, 23, 41, 59, 83]
const NPOS  = 865
const FLOOR = 0.80
const BAND  = [0.70, 0.75, 0.80, 0.85]
const DEPLOY_PIN = joinpath(EXP3, "results", "deploy_pin.json")

include(joinpath(ROOT, "src", "metrics.jl"))   # _sweep, precision_at_recall (the harness metrics)

const GEM_RUNS = joinpath(EXP3, "results", "runs")
# the architecture axis (cell-D recipe, gem the deploy model) and the recipe axis (deployed 34k
# net, different training data). gem is on the architecture axis; D is on the recipe axis.
const ARCH   = [(GEM_RUNS, "gem"), (joinpath(EXP2, "results", "runs"), "width"),
                (GEM_RUNS, "attn"), (GEM_RUNS, "attn2")]
const RECIPE = [(joinpath(EXP1, "results", "runs"), c) for c in ("A", "C", "D", "E")]

# the deployed model's sub-0.5 floor, carried as a corroborating prior and clearly NOT the
# load-bearing number: a different model, a different population (the operational adjudicated set,
# not the dev pool) and a different threshold (0.5, not the recall-0.80 operating point).
const DEPLOYED_FLOOR = (value = 242 / 6435, n_missed = 242, n_adjudicated_pos = 6435,
    source = "baseline handover sec 6 - deployed 20260602-01, confirmed positives scored below 0.5",
    role = "corroborating prior, not load-bearing (different model, population and threshold)")

# ---- load ---------------------------------------------------------------------

# per (model, seed): the recall-0.80 threshold and the positive serial -> score map. The
# threshold is recomputed from the full score set rather than read off metrics.csv, then
# cross-checked against the committed metrics.csv so a silent drift between the read and the
# harness fails loudly.
function load_family(runs_dir, cell)
    metrics = CSV.read(joinpath(runs_dir, "metrics.csv"), DataFrame)
    thr = Dict{Int,Float64}()
    pos = Dict{Int,Dict{Int,Float64}}()
    for s in SEEDS
        df = CSV.read(joinpath(runs_dir, "$(cell)_seed$(s)", "scores_dev.csv"), DataFrame)
        labels = Int.(df.label)
        scores = Float64.(df.score)
        count(==(1), labels) == NPOS ||
            error("$cell seed $s: $(count(==(1), labels)) positives, expected $NPOS")
        t = precision_at_recall(scores, labels; floor = FLOOR).threshold
        row = metrics[(metrics.split .== "dev") .& (string.(metrics.cell) .== cell) .&
                      (metrics.seed .== s), :]
        nrow(row) == 1 || error("$cell seed $s: $(nrow(row)) dev metrics rows, expected 1")
        isapprox(t, Float64(row.threshold[1]); atol = 1e-4) ||
            error("$cell seed $s: recomputed recall-0.80 threshold $t disagrees with metrics.csv $(row.threshold[1])")
        thr[s] = t
        prows = df[df.label .== 1, :]
        pos[s] = Dict(Int(r.serial_id) => Float64(r.score) for r in eachrow(prows))
    end
    return thr, pos
end

# all band thresholds for gem, recomputed per seed for the step-6 feed; the recall-0.80 entry
# coincides with load_family's, recomputed here off the same file so the feed is self-contained.
function gem_band_thresholds()
    out = Dict{Int,Dict{Float64,Float64}}()
    for s in SEEDS
        df = CSV.read(joinpath(GEM_RUNS, "gem_seed$(s)", "scores_dev.csv"), DataFrame)
        labels = Int.(df.label)
        scores = Float64.(df.score)
        out[s] = Dict(r => precision_at_recall(scores, labels; floor = r).threshold for r in BAND)
    end
    return out
end

# ---- miss structure -----------------------------------------------------------

# per positive, how many of the five seeds miss it (score below that seed's recall-0.80 threshold)
function miss_counts(thr, pos, serials)
    out = Dict{Int,Int}()
    for sid in serials
        for s in SEEDS
            haskey(pos[s], sid) || error("serial $sid absent from seed $s")
        end
        out[sid] = count(s -> pos[s][sid] < thr[s], SEEDS)
    end
    return out
end

# the positives a family misses at all five of its seeds' operating points
persistent_misses(thr, pos, serials) =
    sort([sid for (sid, c) in miss_counts(thr, pos, serials) if c == length(SEEDS)])

# ---- step-6 band feed ---------------------------------------------------------

# for one gem seed at each band recall: the forgone-positive set split into the systematic part
# (in the all-axes core, and softly the gem-persistent set) and the stochastic remainder
function band_split(serials, gpos, bandthr, seed, core, gem_pers)
    coreset = Set(core); gemset = Set(gem_pers)
    rows = NamedTuple[]
    for r in BAND
        t = bandthr[seed][r]
        forgone = Set(sid for sid in serials if gpos[seed][sid] < t)
        push!(rows, (recall = r, threshold = t, forgone = length(forgone),
                     systematic_core = length(intersect(forgone, coreset)),
                     systematic_gem  = length(intersect(forgone, gemset)),
                     stochastic_core = length(setdiff(forgone, coreset))))
    end
    return rows
end

# the same split averaged over the five seeds, so the feed does not rest on the deploy seed alone
function band_split_mean(serials, gpos, bandthr, core, gem_pers)
    coreset = Set(core); gemset = Set(gem_pers)
    rows = NamedTuple[]
    for r in BAND
        fg = Float64[]; sc = Float64[]; sg = Float64[]; st = Float64[]
        for s in SEEDS
            forgone = Set(sid for sid in serials if gpos[s][sid] < bandthr[s][r])
            push!(fg, length(forgone))
            push!(sc, length(intersect(forgone, coreset)))
            push!(sg, length(intersect(forgone, gemset)))
            push!(st, length(setdiff(forgone, coreset)))
        end
        push!(rows, (recall = r, forgone = mean(fg), systematic_core = mean(sc),
                     systematic_gem = mean(sg), stochastic_core = mean(st)))
    end
    return rows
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

    # gem first: the deploy model, and the cross-seed (load-bearing) axis
    gthr, gpos = load_family(GEM_RUNS, "gem")
    serials = sort(collect(keys(gpos[SEEDS[1]])))
    length(serials) == NPOS || error("gem: $(length(serials)) positive serials, expected $NPOS")

    arch   = [(cell = c, persistent = persistent_misses(load_family(d, c)..., serials)) for (d, c) in ARCH]
    recipe = [(cell = c, persistent = persistent_misses(load_family(d, c)..., serials)) for (d, c) in RECIPE]

    # every family must carry the identical frozen-split positive set, or the intersection is
    # over different scenes; gpos already pins gem, re-load the rest only to check membership
    for (d, c) in vcat(ARCH, RECIPE)
        _, p = load_family(d, c)
        for s in SEEDS
            Set(keys(p[s])) == Set(serials) ||
                error("$c seed $s: positive serial set differs from gem - split mismatch")
        end
    end

    gmiss = miss_counts(gthr, gpos, serials)
    ghist = [count(==(k), values(gmiss)) for k in 0:5]      # positives missed in exactly k gem seeds
    gem_pers = persistent_misses(gthr, gpos, serials)

    arch_systematic   = sort(collect(intersect((Set(a.persistent) for a in arch)...)))
    recipe_systematic = sort(collect(intersect((Set(r.persistent) for r in recipe)...)))
    core = sort(collect(intersect(Set(arch_systematic), Set(recipe_systematic))))

    deploy_seed = Int(JSON3.read(read(DEPLOY_PIN, String)).chosen_seed)
    bandthr = gem_band_thresholds()
    band_deploy = band_split(serials, gpos, bandthr, deploy_seed, core, gem_pers)
    band_mean   = band_split_mean(serials, gpos, bandthr, core, gem_pers)

    per_family = Dict(vcat([a.cell => length(a.persistent) for a in arch],
                           [r.cell => length(r.persistent) for r in recipe]))

    summary = (pin = PIN, generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        generator = "scripts/fn_core.jl", npos = NPOS, recall_floor = FLOOR, band = BAND,
        axes = (cross_seed = "gem", cross_architecture = [a.cell for a in arch],
                cross_recipe = [r.cell for r in recipe]),
        gem_thresholds = gthr,
        gem_miss_hist = (; (Symbol("missed_in_$k") => ghist[k + 1] for k in 0:5)...),
        gem_persistent = (n = length(gem_pers), serials = gem_pers),
        per_family_persistent = per_family,
        architecture_systematic = (n = length(arch_systematic), serials = arch_systematic),
        recipe_systematic = (n = length(recipe_systematic), serials = recipe_systematic),
        fn_core = (n = length(core), serials = core),
        deploy_seed = deploy_seed,
        band_deploy_seed = band_deploy, band_seed_mean = band_mean,
        deployed_floor_prior = DEPLOYED_FLOOR)

    write_json(outdir, summary)
    write_md(outdir, summary)
    make_figure(joinpath(figdir, "fn_core"), ghist, band_deploy, length(core), length(gem_pers))

    @printf("\nFN core: gem-persistent %d/%d, architecture-systematic %d, recipe-systematic %d, all-axes core %d\n",
            length(gem_pers), NPOS, length(arch_systematic), length(recipe_systematic), length(core))
    println("gem miss histogram (0..5 seeds): ", ghist)
    println("per-family persistent miss: ", sort(collect(per_family)))
    println("band (deploy seed $deploy_seed) recall / forgone / systematic-core / stochastic:")
    for r in band_deploy
        @printf("  %.2f  %3d  %3d  %3d\n", r.recall, r.forgone, r.systematic_core, r.stochastic_core)
    end
end

function write_json(outdir, s)
    open(joinpath(outdir, "fn_core.json"), "w") do io; JSON3.pretty(io, s) end
end

function write_md(outdir, s)
    open(joinpath(outdir, "fn_core.md"), "w") do io
        println(io, "# Cross-model false-negative core (iws-13 step 4)\n")
        println(io, "Generated $(s.generated) * `scripts/fn_core.jl` * frozen dev split ",
                    "`$(s.pin)` ($(s.npos) positives) * a miss is a positive scoring below that ",
                    "(model, seed)'s recall-$(s.recall_floor) threshold. The systematic-miss ",
                    "estimate the operating point (step 6) is set against. Descriptive, not a ",
                    "hypothesis test.\n")
        println(io, "## The funnel (persistent misses, strict to loose)\n")
        println(io, "| axis | families (all five seeds each) | persistent-miss set | n |")
        println(io, "|---|---|---|---|")
        @printf(io, "| cross-seed | gem | gem-persistent | %d |\n", s.gem_persistent.n)
        @printf(io, "| cross-architecture | %s | architecture-systematic | %d |\n",
                join(s.axes.cross_architecture, ", "), s.architecture_systematic.n)
        @printf(io, "| cross-recipe | %s | recipe-systematic | %d |\n",
                join(s.axes.cross_recipe, ", "), s.recipe_systematic.n)
        @printf(io, "| all axes | every family | **FN core** | **%d** |\n", s.fn_core.n)
        h = s.gem_miss_hist
        println(io, "\ngem miss histogram (positives missed in exactly 0..5 of its seeds): ",
                "$(h.missed_in_0) / $(h.missed_in_1) / $(h.missed_in_2) / $(h.missed_in_3) / ",
                "$(h.missed_in_4) / $(h.missed_in_5).\n")
        println(io, "## Step-6 feed: forgone recall split across the band (deploy seed $(s.deploy_seed))\n")
        println(io, "| recall | threshold | forgone | systematic (core) | systematic (gem 5/5) | stochastic |")
        println(io, "|---|---|---|---|---|---|")
        for r in s.band_deploy_seed
            @printf(io, "| %.2f | %.4f | %d | %d | %d | %d |\n",
                    r.recall, r.threshold, r.forgone, r.systematic_core, r.systematic_gem, r.stochastic_core)
        end
        println(io, "\nThe operating point (step 6) is chosen so the forgone recall is dominantly ",
                    "stochastic - recoverable on a later reprocessing pass - rather than core ",
                    "(systematic). Counts are set membership, not a percentage assumed to transfer.\n")
        println(io, "## Corroborating prior (not the number)\n")
        @printf(io, "Deployed `20260602-01` floor: %d of %d adjudicated positives scored below 0.5 (~%.1f%%), %s. %s.\n\n",
                s.deployed_floor_prior.n_missed, s.deployed_floor_prior.n_adjudicated_pos,
                100 * s.deployed_floor_prior.value, s.deployed_floor_prior.source, s.deployed_floor_prior.role)
        println(io, "## Caveats\n")
        println(io, "The dev positives are the verified-unanimous pool, so the fainter, ambiguous ",
                    "true positives (adjudicated inconclusive) are absent - this core UNDER-states ",
                    "the operational systematic-miss rate, the opposite direction to the FP ceiling's ",
                    "conservatism (critique #4). Seed-persistence is the within-model recoverability ",
                    "proxy and cross-architecture/recipe persistence the between-model one; neither is ",
                    "the production reprocessing mechanism exactly, so 'systematic' is scoped to this ",
                    "model family and this data, not 'permanent'. The cross-architecture and ",
                    "cross-recipe axes are what keep a gem-defined core from being circular ",
                    "(critique #7): a miss shared by models that never saw the same training data is ",
                    "not a gem quirk. Footprint/label provenance as in AH3.")
    end
end

# Two panels: the gem cross-seed miss histogram with the funnel sizes called out, and the
# step-6 band split - forgone positives at each operating point, the systematic core drawn
# inside the forgone bar so the stochastic remainder reads off directly.
function make_figure(base, ghist, band_deploy, ncore, ngem_pers)
    fig = Figure(size = (860, 380))

    ax1 = Axis(fig[1, 1]; xlabel = "gem seeds missing the positive", ylabel = "positives",
               title = "Cross-seed miss persistence (gem)", xticks = 0:5)
    barplot!(ax1, 0:5, ghist; color = :steelblue)
    text!(ax1, 5, ghist[6]; text = "  gem 5/5: $(ngem_pers)\n  all-axes core: $(ncore)",
          fontsize = 10, color = :gray30, align = (:left, :top))

    xs = 1:length(band_deploy)
    forg = [r.forgone for r in band_deploy]
    sysc = [r.systematic_core for r in band_deploy]
    ax2 = Axis(fig[1, 2]; xlabel = "recall operating point", ylabel = "forgone positives",
               title = "Forgone recall: systematic vs stochastic",
               xticks = (collect(xs), [string(r.recall) for r in band_deploy]))
    barplot!(ax2, xs, forg; color = (:steelblue, 0.45), label = "stochastic + core")
    barplot!(ax2, xs, sysc; color = :crimson, label = "systematic (core)")
    axislegend(ax2; position = :rt, framevisible = true)

    Label(fig[2, :], "dev positives are the verified-unanimous pool, so the core under-states the operational systematic-miss rate (critique #4)";
          fontsize = 9, color = :gray40, tellwidth = false)

    save(base * ".pdf", fig)
    save(base * ".png", fig; px_per_unit = 2)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
