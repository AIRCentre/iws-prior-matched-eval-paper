# S3 stage 2a — spatial structure of the verified positives, diagnostic only.
#
# Reads the pinned dataset manifest, keeps the positives, and characterises how
# the positive scene-centres sit relative to one another: great-circle k-NN
# distances for k in {1,3,5,10}, a sorted k-distance curve (the read for a
# neighbourhood radius), a log-distance histogram, and a world map with
# coastlines. No clustering and no radius are chosen here — that comes off these
# artefacts, with Jay, not inside this script.
#
# usage: julia --project=<analysis env> nn_diagnostics.jl <manifest.csv> <outdir>

using CSV, DataFrames, Statistics, JSON3
using CairoMakie, GeoMakie
CairoMakie.activate!()

const R_EARTH_KM = 6371.0
const KS = (1, 3, 5, 10)
const ASOF = "20260621T120557Z"

function haversine_km(lon1, lat1, lon2, lat2)
    φ1 = deg2rad(lat1)
    φ2 = deg2rad(lat2)
    dφ = φ2 - φ1
    dλ = deg2rad(lon2 - lon1)
    a = sin(dφ / 2)^2 + cos(φ1) * cos(φ2) * sin(dλ / 2)^2
    return 2 * R_EARTH_KM * asin(min(1.0, sqrt(a)))
end

# A couple of known great-circle distances, so a silent sign/units slip can't
# propagate into the whole distribution.
function selfcheck()
    @assert haversine_km(10.0, 45.0, 10.0, 45.0) == 0.0
    @assert abs(haversine_km(0.0, 0.0, 1.0, 0.0) - 111.195) < 0.01   # 1° lon at the equator
    @assert abs(haversine_km(0.0, 0.0, 0.0, 90.0) - 10007.54) < 0.1  # equator to pole
end

# Distance to the 1st…maxk-th nearest *other* positive, per point. Brute force:
# at n≈6.9k this is ~47M evals, a few seconds, and it keeps the analysis env
# free of a spatial-index dependency.
function knn_distances(lon::Vector{Float64}, lat::Vector{Float64}, maxk::Int)
    n = length(lon)
    @assert n > maxk "need more than $maxk points, have $n"
    out = zeros(Float64, n, maxk)
    d = Vector{Float64}(undef, n)
    for i in 1:n
        @inbounds for j in 1:n
            d[j] = i == j ? Inf : haversine_km(lon[i], lat[i], lon[j], lat[j])
        end
        nearest = partialsort(d, 1:maxk)   # the maxk smallest, ascending
        @inbounds for j in 1:maxk
            out[i, j] = nearest[j]
        end
    end
    return out
end

function main(csv_path, outdir)
    selfcheck()
    mkpath(outdir)

    df = CSV.read(csv_path, DataFrame)
    cols = names(df)
    @assert "label" in cols "manifest missing :label"
    @assert "centre_lon" in cols && "centre_lat" in cols "manifest missing centre_lon/centre_lat"

    pos = df[df.label .== 1, :]
    npos = nrow(pos)
    println("positives in manifest: ", npos)
    @assert npos == 6868 "expected 6868 positives at pin $ASOF, got $npos"

    lon = Float64.(pos.centre_lon)
    lat = Float64.(pos.centre_lat)

    maxk = maximum(KS)
    knn = @time knn_distances(lon, lat, maxk)

    # A 1-NN distance of exactly zero is two positives on the same coordinate —
    # a genuine near-duplicate, worth knowing before any radius is set.
    nzero1 = count(==(0.0), @view knn[:, 1])
    println("exact-coincident 1-NN (distance 0 km): ", nzero1)

    probs = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99, 1.0]
    summary = Dict(
        "as_of" => ASOF,
        "n_positives" => npos,
        "earth_radius_km" => R_EARTH_KM,
        "distance_unit" => "km",
        "n_zero_1nn" => nzero1,
        "quantile_probs" => probs,
        "knn" => Dict(
            "k$(k)" => Dict(
                "quantiles_km" => quantile(knn[:, k], probs),
                "mean_km" => mean(@view knn[:, k]),
            ) for k in KS
        ),
    )
    open(joinpath(outdir, "positives_nn_summary_$(ASOF).json"), "w") do io
        JSON3.pretty(io, JSON3.write(summary))
    end

    # Sorted k-distance curve — the DBSCAN-style read for where a neighbourhood
    # radius sits. Log y so the within-hotspot (km) and between-hotspot
    # (hundreds–thousands km) regimes are both legible; zeros floored for the
    # log axis only, their true count is in the JSON.
    fig1 = Figure(size = (900, 600))
    ax1 = Axis(fig1[1, 1];
        xlabel = "point rank (descending by distance)",
        ylabel = "distance to k-th nearest positive (km)",
        yscale = log10,
        title = "Sorted k-distance — verified positives ($(npos) pts, as-of $(ASOF))")
    for k in KS
        v = sort(knn[:, k]; rev = true)
        v = map(x -> x <= 0 ? 0.01 : x, v)
        lines!(ax1, 1:npos, v; label = "k = $k")
    end
    axislegend(ax1; position = :rt)
    save(joinpath(outdir, "positives_kdist_curve_$(ASOF).png"), fig1)

    # 1-NN distribution in log10(km) — multimodality here is the hotspot
    # signature (a tight near-duplicate mode, a between-hotspot mode).
    d1 = filter(>(0.0), knn[:, 1])
    fig2 = Figure(size = (900, 600))
    ax2 = Axis(fig2[1, 1];
        xlabel = "log10(1-NN distance / km)",
        ylabel = "count",
        title = "1-NN great-circle distance — verified positives (as-of $(ASOF))")
    hist!(ax2, log10.(d1); bins = 60)
    save(joinpath(outdir, "positives_nn_hist_$(ASOF).png"), fig2)

    # Where the positives actually are. Natural Earth projection, 110m coastlines
    # (shipped with GeoMakie, no download). Orientation, not feature attribution.
    fig3 = Figure(size = (1200, 700))
    ga = GeoAxis(fig3[1, 1]; dest = "+proj=natearth",
        title = "Verified positive scene-centres ($(npos), as-of $(ASOF))")
    lines!(ga, GeoMakie.coastlines(); color = (:gray30, 0.6), linewidth = 0.4)
    scatter!(ga, lon, lat; markersize = 3, color = (:firebrick, 0.5))
    save(joinpath(outdir, "positives_map_$(ASOF).png"), fig3)

    println("artefacts written to ", outdir)
end

main(ARGS[1], ARGS[2])
