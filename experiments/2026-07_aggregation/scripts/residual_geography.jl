#!/usr/bin/env julia
# residual_geography.jl - AH3 follow-on (iws-12, D37). Characterises gem's residual-12 (the
# core scenes gem still fires on all five seeds; confuser_read.json gem_residual) against the
# 20 it cleared: is the residue spatially clustered the way the 40-core was, which of the
# three 152.84E anchors sit in it, and is it a harder sub-family than the cleared set. Same
# clustering read as fp_core_geography.jl - mean nearest-neighbour great-circle distance vs a
# Monte-Carlo null of same-size draws from the dev negatives - on each set, plus the polar
# fraction. Because the residual is n=12 a single far point can carry the mean, so a
# leave-one-out is reported alongside it: drop each scene in turn, and re-read the residual
# with the most influential point removed. Input to the precision-ceiling read, NOT a
# statistic: small-n, doubly conditioned (gem's all-five cut on a 40-set already conditioned
# on the factorial errors). Dev only, CPU, no GPU.
#
#   julia --project=<iter3 analysis> residual_geography.jl [--outdir DIR]

using CSV, DataFrames, CairoMakie, JSON3, Statistics, Random, Dates, Printf

include(joinpath(@__DIR__, "build_confuser_set.jl"))   # haversine, SITE_A_ANCHORS, EXP2/EXP3/ROOT/PIN

const READ   = joinpath(EXP3, "results", "confuser_read.json")
const COORDS = joinpath(EXP2, "results", "dev_coords_$(PIN).csv")
const NDRAW    = 2000
const NULLSEED = 11
const POLAR    = 60.0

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

# mean-NN with each point dropped in turn - exposes how much one scene carries the dispersion
function loo_mean_nn(lons, lats)
    n = length(lons)
    return [mean_nn(vcat(lons[1:i-1], lons[i+1:end]), vcat(lats[1:i-1], lats[i+1:end])) for i in 1:n]
end

# clustering + polar read for one set against a same-size null drawn from the dev negatives
function read_set(ser, coordmap, negl, nega, rng)
    n = length(ser)
    lons = [coordmap[s][1] for s in ser]; lats = [coordmap[s][2] for s in ser]
    nn = mean_nn(lons, lats)
    polar = count(>(POLAR), abs.(lats)) / n
    N = length(negl)
    null_nn = Vector{Float64}(undef, NDRAW)
    null_pl = Vector{Float64}(undef, NDRAW)
    for d in 1:NDRAW
        idx = randperm(rng, N)[1:n]
        null_nn[d] = mean_nn(negl[idx], nega[idx])
        null_pl[d] = count(k -> abs(nega[k]) > POLAR, idx) / n
    end
    nn_p = (count(<=(nn), null_nn) + 1) / (NDRAW + 1)   # P(null at least as clustered)
    pl_p = (count(>=(polar), null_pl) + 1) / (NDRAW + 1)
    return (n = n, mean_nn_km = nn, null_nn_km = mean(null_nn), nn_p = nn_p,
            polar_frac = polar, null_polar = mean(null_pl), polar_p = pl_p)
end

function main()
    outdir = (length(ARGS) == 2 && ARGS[1] == "--outdir") ? ARGS[2] : joinpath(EXP3, "results")
    figdir = joinpath(outdir, "figures"); mkpath(figdir)

    j = JSON3.read(read(READ, String))
    residual = sort(Int.(collect(j.core.gem_residual)))
    cleared  = sort(Int.(collect(j.core.gem_cleared)))

    coords = CSV.read(COORDS, DataFrame)
    neg = coords[coords.label .== 0, :]
    coordmap = Dict(Int(r.serial_id) => (Float64(r.centre_lon), Float64(r.centre_lat))
                    for r in eachrow(neg))
    negl = Float64.(neg.centre_lon); nega = Float64.(neg.centre_lat)

    rng = MersenneTwister(NULLSEED)
    res = read_set(residual, coordmap, negl, nega, rng)
    cle = read_set(cleared,  coordmap, negl, nega, rng)

    # leave-one-out on the residual, then re-read with the most influential scene dropped
    rlons = [coordmap[s][1] for s in residual]; rlats = [coordmap[s][2] for s in residual]
    loo = loo_mean_nn(rlons, rlats)
    infl_i = argmin(loo)                       # removing this point most reduces the dispersion
    infl_serial = residual[infl_i]
    res_drop = read_set(setdiff(residual, [infl_serial]), coordmap, negl, nega, MersenneTwister(NULLSEED))

    anc_res = [a for a in SITE_A_ANCHORS if a in Set(residual)]
    anc_cle = [a for a in SITE_A_ANCHORS if a in Set(cleared)]
    placed = sort(vcat(anc_res, anc_cle))
    issetequal(placed, SITE_A_ANCHORS) ||
        @warn "not all 152.84E anchors are in residual or cleared" placed anchors = SITE_A_ANCHORS

    loo_info = (full = res.mean_nn_km, min = minimum(loo), max = maximum(loo),
                influential = infl_serial, dropped = res_drop)
    write_outputs(outdir, residual, cleared, res, cle, anc_res, anc_cle, loo_info)
    make_figure(joinpath(figdir, "residual_geography"), residual, cleared, coordmap, negl, nega)

    @printf("\nresidual-12 vs cleared-20 geography:\n")
    @printf("  residual n=%d  mean-NN %.1f km (null %.1f) p=%.3f  polar %.2f p=%.3f\n",
            res.n, res.mean_nn_km, res.null_nn_km, res.nn_p, res.polar_frac, res.polar_p)
    @printf("  cleared  n=%d  mean-NN %.1f km (null %.1f) p=%.3f  polar %.2f p=%.3f\n",
            cle.n, cle.mean_nn_km, cle.null_nn_km, cle.nn_p, cle.polar_frac, cle.polar_p)
    @printf("  residual LOO mean-NN: full %.1f, range [%.1f, %.1f]; drop %d -> %.1f km, null p=%.3f\n",
            res.mean_nn_km, minimum(loo), maximum(loo), infl_serial,
            res_drop.mean_nn_km, res_drop.nn_p)
    println("  152.84E anchors: residual ", anc_res, "  cleared ", anc_cle)
end

function write_outputs(outdir, residual, cleared, res, cle, anc_res, anc_cle, loo)
    summary = (pin = PIN, generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
               generator = "scripts/residual_geography.jl", null = "MersenneTwister($NULLSEED)",
               n_draws = NDRAW, polar_deg = POLAR,
               residual = (serials = residual, stats = res, anchors = anc_res,
                           loo = (full_mean_nn = loo.full, min_mean_nn = loo.min,
                                  max_mean_nn = loo.max, influential_serial = loo.influential,
                                  dropped_stats = loo.dropped)),
               cleared  = (serials = cleared,  stats = cle, anchors = anc_cle))
    open(joinpath(outdir, "residual_geography.json"), "w") do io; JSON3.pretty(io, summary) end

    open(joinpath(outdir, "residual_geography.md"), "w") do io
        println(io, "# Residual-core geography (AH3 follow-on)\n")
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) * ",
                    "gem's residual-12 (still fired all five seeds) vs the 20 gem cleared, off ",
                    "`confuser_read.json`. Clustering = mean nearest-neighbour great-circle distance ",
                    "vs $NDRAW same-size draws from the dev negatives (MersenneTwister $NULLSEED); ",
                    "polar = |lat| > $(Int(POLAR))deg. Interpretability and the ceiling input, not a ",
                    "statistic: small-n, doubly conditioned (gem's all-five cut on a 40-set already ",
                    "conditioned on the factorial errors).\n")
        println(io, "| set | n | mean-NN km | null km | NN p | polar | polar p |")
        println(io, "|---|---|---|---|---|---|---|")
        @printf(io, "| residual | %d | %.1f | %.1f | %.3f | %.2f | %.3f |\n",
                res.n, res.mean_nn_km, res.null_nn_km, res.nn_p, res.polar_frac, res.polar_p)
        @printf(io, "| cleared | %d | %.1f | %.1f | %.3f | %.2f | %.3f |\n",
                cle.n, cle.mean_nn_km, cle.null_nn_km, cle.nn_p, cle.polar_frac, cle.polar_p)
        println(io, "\n## Residual leave-one-out (single-point leverage)\n")
        @printf(io, "- Full mean-NN %.1f km; leave-one-out range [%.1f, %.1f] km.\n",
                loo.full, loo.min, loo.max)
        @printf(io, "- Most influential scene %d; dropping it gives mean-NN %.1f km over the remaining %d, null p=%.3f.\n",
                loo.influential, loo.dropped.mean_nn_km, loo.dropped.n, loo.dropped.nn_p)
        println(io, "\n## 152.84E anchors\n")
        println(io, "- residual: ", isempty(anc_res) ? "none" : join(anc_res, ", "))
        println(io, "- cleared: ",  isempty(anc_cle) ? "none" : join(anc_cle, ", "))
    end
    return nothing
end

function make_figure(base, residual, cleared, coordmap, negl, nega)
    fig = Figure(size = (1100, 620))
    ax = Axis(fig[1, 1]; xlabel = "longitude", ylabel = "latitude", limits = (-180, 180, -90, 90),
              title = "gem residual-$(length(residual)) vs cleared-$(length(cleared)) over dev negatives")
    hlines!(ax, [0.0, POLAR, -POLAR]; color = (:gray70, 0.5), linewidth = 0.4, linestyle = :dash)
    scatter!(ax, negl, nega; markersize = 2, color = (:gray60, 0.15), label = "dev negative")
    scatter!(ax, [coordmap[s][1] for s in cleared], [coordmap[s][2] for s in cleared];
             markersize = 8, color = (:seagreen, 0.85), label = "cleared by gem")
    scatter!(ax, [coordmap[s][1] for s in residual], [coordmap[s][2] for s in residual];
             markersize = 10, marker = :star5, color = :firebrick,
             strokecolor = :black, strokewidth = 0.5, label = "gem residual")
    axislegend(ax; position = :lt, framevisible = true)
    save(base * ".pdf", fig)
    save(base * ".png", fig; px_per_unit = 2)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
