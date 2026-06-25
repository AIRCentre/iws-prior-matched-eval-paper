# fp_core_geography.jl — A4 input (iteration-2). Maps the irreducible false-positive
# core — the dev negatives every cell at every seed gets wrong at its own recall-0.80
# operating point — and asks whether that permanent-confuser core is spatially special
# relative to the dev negatives it is drawn from: polar-concentrated, clustered. Settles
# the confuser note's open, single-seed question (results/confuser_sites.md) at the level
# of the cross-seed core. Dev-only, CPU, no GPU.
#
# The base for every comparison is the dev NEGATIVES, not equal area: WV/orbit sampling
# already over-samples high latitude, so enrichment over the negative distribution
# isolates the model's behaviour from the sampling geometry. One Monte-Carlo null —
# same-size draws without replacement from the dev negatives — serves both the
# polar-fraction and the clustering tests, so the two reads share one coherent null.
#
#   julia --project=<iter2 analysis> fp_core_geography.jl

using CSV, DataFrames, CairoMakie, JSON3, Statistics, Random

include(joinpath(@__DIR__, "phase0_sets.jl"))   # error_sets, core

const PIN    = "20260621T120557Z"
const HERE   = @__DIR__
const ITER   = normpath(joinpath(HERE, ".."))
const RUNS   = normpath(joinpath(ITER, "..", "2026-06_prior-aware-retrain", "results", "runs"))
const COORDS = joinpath(ITER, "results", "dev_coords_$(PIN).csv")
const OUTDIR = joinpath(ITER, "results")
const FIGDIR = joinpath(OUTDIR, "figures")
const CELLS  = ["A", "C", "D", "E"]
const SEEDS  = [11, 23, 41, 59, 83]
const NDRAW  = 2000
const SEED   = 11
const POLAR  = 60.0   # |lat| > POLAR counts as high-latitude
# the 152.84E Antarctic confuser site's dev-firing serials (results/confuser_sites.md)
const CONFUSER = [321996, 1380174, 1489100]

function haversine(lo1, la1, lo2, la2)
    R = 6371.0
    φ1, φ2 = deg2rad(la1), deg2rad(la2)
    dφ = deg2rad(la2 - la1); dλ = deg2rad(lo2 - lo1)
    a = sin(dφ / 2)^2 + cos(φ1) * cos(φ2) * sin(dλ / 2)^2
    return 2R * asin(min(1.0, sqrt(a)))
end

# mean nearest-neighbour great-circle distance over a set of points
function mean_nn(lons, lats)
    n = length(lons)
    n < 2 && return NaN
    tot = 0.0
    @inbounds for i in 1:n
        best = Inf
        for j in 1:n
            i == j && continue
            d = haversine(lons[i], lats[i], lons[j], lats[j])
            d < best && (best = d)
        end
        tot += best
    end
    return tot / n
end

function load_core()
    metrics = CSV.read(joinpath(RUNS, "metrics.csv"), DataFrame)
    dev = metrics[metrics.split .== "dev", :]
    sets = Set{Int}[]
    wobble = 0
    for c in CELLS, s in SEEDS
        row = dev[(dev.cell .== c) .& (dev.seed .== s), :]
        nrow(row) == 1 || error("metrics.csv: expected one dev row for $c seed $s")
        df = CSV.read(joinpath(RUNS, "$(c)_seed$(s)", "scores_dev.csv"), DataFrame)
        es = error_sets(df.serial_id, df.score, df.label, row.threshold[1])
        push!(sets, es.fp)
        wobble = max(wobble, abs(es.n_fp - row.fp[1]))
    end
    wobble <= 2 || error("FP reproduction off by $wobble (> 2) — join error, not rounding")
    return core(sets), wobble
end

function main()
    mkpath(FIGDIR)
    hard_core, wobble = load_core()
    coords = CSV.read(COORDS, DataFrame)
    neg = coords[coords.label .== 0, :]
    negset = Set(neg.serial_id)

    issubset(hard_core, negset) || error("core contains a non-negative or non-dev serial")
    cdf = neg[in.(neg.serial_id, Ref(hard_core)), :]
    ncore = nrow(cdf)
    ncore >= 2 || error("core too small ($ncore) for the geography read")

    # --- latitude enrichment over the negative base ---
    edges = collect(-90.0:15.0:90.0)
    nb = length(edges) - 1
    band(la) = clamp(searchsortedlast(edges, la), 1, nb)
    core_h = zeros(Int, nb); neg_h = zeros(Int, nb)
    for la in cdf.centre_lat; core_h[band(la)] += 1; end
    for la in neg.centre_lat; neg_h[band(la)] += 1; end
    core_f = core_h ./ ncore
    neg_f = neg_h ./ nrow(neg)
    enrich = [neg_f[b] > 0 ? core_f[b] / neg_f[b] : NaN for b in 1:nb]

    # --- one Monte-Carlo null: same-size draws without replacement from the negatives ---
    rng = MersenneTwister(SEED)
    negl = Float64.(neg.centre_lon); nega = Float64.(neg.centre_lat); N = nrow(neg)
    polar_core = count(>(POLAR), abs.(cdf.centre_lat)) / ncore
    nn_core = mean_nn(Float64.(cdf.centre_lon), Float64.(cdf.centre_lat))
    null_polar = Vector{Float64}(undef, NDRAW)
    null_nn = Vector{Float64}(undef, NDRAW)
    for d in 1:NDRAW
        idx = randperm(rng, N)[1:ncore]
        null_polar[d] = count(k -> abs(nega[k]) > POLAR, idx) / ncore
        null_nn[d] = mean_nn(negl[idx], nega[idx])
    end
    polar_p = (count(>=(polar_core), null_polar) + 1) / (NDRAW + 1)  # P(null at least as polar)
    nn_p = (count(<=(nn_core), null_nn) + 1) / (NDRAW + 1)           # P(null at least as clustered)
    polar_base = count(>(POLAR), abs.(nega)) / N

    conf = coords[in.(coords.serial_id, Ref(Set(CONFUSER))), :]
    confuser_in_core = [(serial = s, in_core = s in hard_core) for s in CONFUSER]

    # ---- figures ----
    let
        fig = Figure(size = (1100, 620))
        ax = Axis(fig[1, 1]; xlabel = "longitude", ylabel = "latitude",
                  limits = (nothing, nothing, -90, 90),
                  title = "Irreducible FP core ($ncore) over dev negatives ($(nrow(neg))) — recall 0.80, all 20 runs")
        vlines!(ax, [0.0]; color = (:gray70, 0.5), linewidth = 0.4)
        hlines!(ax, [0.0, POLAR, -POLAR]; color = (:gray70, 0.5), linewidth = 0.4, linestyle = :dash)
        scatter!(ax, negl, nega; markersize = 2, color = (:gray55, 0.18), label = "dev negative")
        scatter!(ax, Float64.(cdf.centre_lon), Float64.(cdf.centre_lat);
                 markersize = 6, color = (:firebrick, 0.8), label = "FP core ($ncore)")
        if nrow(conf) > 0
            scatter!(ax, Float64.(conf.centre_lon), Float64.(conf.centre_lat);
                     markersize = 13, marker = :star5, color = :gold,
                     strokecolor = :black, strokewidth = 0.5, label = "152.84°E confuser")
        end
        axislegend(ax; position = :lt, framevisible = true)
        save(joinpath(FIGDIR, "fp_core_map.pdf"), fig)
        save(joinpath(FIGDIR, "fp_core_map.png"), fig)
    end
    let
        centres = (edges[1:end-1] .+ edges[2:end]) ./ 2
        good = .!isnan.(enrich)
        fig = Figure(size = (560, 420))
        ax = Axis(fig[1, 1]; xlabel = "latitude band centre", ylabel = "core share / negative share",
                  title = "FP-core latitude enrichment over dev negatives")
        barplot!(ax, centres[good], enrich[good]; color = :firebrick)
        hlines!(ax, [1.0]; color = :black, linestyle = :dash)
        save(joinpath(FIGDIR, "fp_core_latitude.pdf"), fig)
        save(joinpath(FIGDIR, "fp_core_latitude.png"), fig)
    end

    # ---- summary ----
    summary = (
        provenance = (source = "iteration-1 results/runs", pin = PIN, coords = basename(COORDS),
                      n_draws = NDRAW, rng = "MersenneTwister($SEED)", polar_deg = POLAR, fp_wobble = wobble),
        core = (n = ncore,),
        latitude = (edges = edges, core_count = core_h, neg_count = neg_h,
                    enrichment = [isnan(x) ? nothing : x for x in enrich]),
        polar = (core_frac = polar_core, neg_base_frac = polar_base, null_p = polar_p),
        clustering = (core_mean_nn_km = nn_core, null_mean_nn_km = mean(null_nn), null_p = nn_p),
        confuser_site = confuser_in_core,
    )
    open(joinpath(OUTDIR, "fp_core_geography.json"), "w") do io
        JSON3.pretty(io, summary)
    end
    open(joinpath(OUTDIR, "fp_core_geography.md"), "w") do io
        println(io, "# FP-core geography (A4 input)\n")
        println(io, "Irreducible core = the **$ncore** dev negatives false-positive in every cell at ",
                    "every seed at recall 0.80 (all 20 runs; FP-reproduction wobble $wobble). Base for ",
                    "every comparison is the $(nrow(neg)) dev negatives. Monte-Carlo null: $NDRAW same-size ",
                    "draws without replacement from the dev negatives (MersenneTwister $SEED).\n")
        println(io, "## Polar concentration (|lat| > $(Int(POLAR))°)\n")
        println(io, "- Core $(round(polar_core, digits=3)) vs negative base $(round(polar_base, digits=3)); ",
                    "null P(≥ core) = $(round(polar_p, digits=3)).\n")
        println(io, "## Clustering (mean nearest-neighbour great-circle distance)\n")
        println(io, "- Core $(round(nn_core, digits=1)) km vs null mean $(round(mean(null_nn), digits=1)) km; ",
                    "null P(≤ core) = $(round(nn_p, digits=3)).\n")
        println(io, "## 152.84°E confuser scenes in the cross-seed core?\n")
        for cs in confuser_in_core
            println(io, "- serial $(cs.serial): $(cs.in_core ? "in core" : "not in core")")
        end
        println(io, "\n## Latitude enrichment (core share / negative share)\n")
        for b in 1:nb
            println(io, "- [$(Int(edges[b])), $(Int(edges[b+1]))): core $(core_h[b]), neg $(neg_h[b]), ",
                        "enrichment $(isnan(enrich[b]) ? "—" : round(enrich[b], digits=2))")
        end
    end

    println("core $ncore; polar core/base $(round(polar_core,digits=3))/$(round(polar_base,digits=3)) ",
            "p=$(round(polar_p,digits=3)); nn core/null $(round(nn_core,digits=1))/",
            "$(round(mean(null_nn),digits=1)) km p=$(round(nn_p,digits=3))")
    println("confuser in core: ", confuser_in_core)
    println("wrote fp_core_geography.{md,json} and figures/fp_core_*")
end

main()
