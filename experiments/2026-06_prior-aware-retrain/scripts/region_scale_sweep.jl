# S3 stage 2a, regional read — components of the verified positives swept from
# near-twin scale out to basin scale, to settle whether the spatial structure is
# two-tier (a near-twin scale and a regional scale with a gap between) or a
# continuum. The footprint check killed the 5 km unit and set ~20 km overlap as
# the leakage floor; this asks what sits above it, and counts the blobs so the
# algorithm's regional partition can be checked against the eye.
#
# Same connected-components machinery as the radius sweep, just carried across a
# log-spaced range. Diagnostic only — no unit chosen, no ids emitted. Read with
# Jay off the curve and the blob maps, same as before.
#
# usage: julia --project=<analysis env> region_scale_sweep.jl <manifest.csv> <outdir>

using CSV, DataFrames, Statistics, JSON3
using CairoMakie, GeoMakie

CairoMakie.activate!()

const R_EARTH_KM = 6371.0
const SIDE_KM = 20.0                       # WV footprint, the leakage floor from the footprint check
const RADII_KM = (5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0)
const MAP_RADII_KM = (100.0, 200.0, 300.0)
const TOPK = 12
const ASOF = "20260621T120557Z"

function haversine_km(lon1, lat1, lon2, lat2)
    φ1 = deg2rad(lat1)
    φ2 = deg2rad(lat2)
    dφ = φ2 - φ1
    dλ = deg2rad(lon2 - lon1)
    a = sin(dφ / 2)^2 + cos(φ1) * cos(φ2) * sin(dλ / 2)^2
    return 2 * R_EARTH_KM * asin(min(1.0, sqrt(a)))
end

function selfcheck()
    @assert haversine_km(10.0, 45.0, 10.0, 45.0) == 0.0
    @assert abs(haversine_km(0.0, 0.0, 1.0, 0.0) - 111.195) < 0.01
    @assert abs(haversine_km(0.0, 0.0, 0.0, 90.0) - 10007.54) < 0.1
end

function uf_find(parent, x)
    root = x
    while parent[root] != root
        root = parent[root]
    end
    while parent[x] != root
        parent[x], x = root, parent[x]
    end
    return root
end

function uf_union!(parent, rnk, a, b)
    ra = uf_find(parent, a)
    rb = uf_find(parent, b)
    ra == rb && return
    if rnk[ra] < rnk[rb]
        parent[ra] = rb
    elseif rnk[ra] > rnk[rb]
        parent[rb] = ra
    else
        parent[rb] = ra
        rnk[ra] += 1
    end
end

function cluster_diameter(lon, lat, members)
    m = length(members)
    m <= 1 && return 0.0
    dmax = 0.0
    @inbounds for a in 1:m-1, b in a+1:m
        d = haversine_km(lon[members[a]], lat[members[a]], lon[members[b]], lat[members[b]])
        d > dmax && (dmax = d)
    end
    return dmax
end

function roots_of(parent)
    n = length(parent)
    return [uf_find(parent, x) for x in 1:n]
end

function summarise(label, parent, lon, lat)
    roots = roots_of(parent)
    sizecount = Dict{Int,Int}()
    for r in roots
        sizecount[r] = get(sizecount, r, 0) + 1
    end
    sizes = collect(values(sizecount))
    order = sort(sizes; rev = true)
    largest_root = argmax(sizecount)            # key of the max value
    largest = findall(==(largest_root), roots)
    diam = cluster_diameter(lon, lat, largest)
    nsg = count(==(1), sizes)
    println(label, "  components=", length(sizes), "  singletons=", nsg,
        "  max_size=", order[1], "  largest_diam_km=", round(diam; digits = 1))
    return Dict(
        "n_components" => length(sizes),
        "n_singletons" => nsg,
        "n_nonsingleton" => length(sizes) - nsg,
        "size_max" => order[1],
        "size_p50" => quantile(sizes, 0.50),
        "size_p90" => quantile(sizes, 0.90),
        "size_p99" => quantile(sizes, 0.99),
        "top5_sizes" => order[1:min(5, length(order))],
        "largest_cluster_diameter_km" => diam,
    )
end

# colour the TOPK biggest components, grey the rest — a regional partition you
# can lay against the obvious blobs on the world map
function blob_map(outdir, lon, lat, parent, radius_km)
    roots = roots_of(parent)
    sizecount = Dict{Int,Int}()
    for r in roots
        sizecount[r] = get(sizecount, r, 0) + 1
    end
    ranked = sort(collect(keys(sizecount)); by = r -> sizecount[r], rev = true)
    topk = ranked[1:min(TOPK, length(ranked))]
    cg = cgrad(:tab20)

    fig = Figure(size = (1200, 700))
    ga = GeoAxis(fig[1, 1]; dest = "+proj=natearth",
        title = "Components at $(Int(radius_km)) km — $(length(sizecount)) total, $(TOPK) largest coloured (as-of $(ASOF))")
    lines!(ga, GeoMakie.coastlines(); color = (:gray30, 0.6), linewidth = 0.4)
    scatter!(ga, lon, lat; markersize = 3, color = (:gray70, 0.3))
    for (k, r) in enumerate(topk)
        idx = findall(==(r), roots)
        scatter!(ga, lon[idx], lat[idx]; markersize = 5, color = cg[(k - 0.5) / TOPK])
    end
    save(joinpath(outdir, "positives_blobs_r$(Int(radius_km))_$(ASOF).png"), fig)
end

function main(csv_path, outdir)
    selfcheck()
    mkpath(outdir)

    df = CSV.read(csv_path, DataFrame)
    cols = names(df)
    @assert "label" in cols "manifest missing :label"
    @assert "centre_lon" in cols && "centre_lat" in cols "manifest missing centre_lon/centre_lat"
    pos = df[df.label .== 1, :]
    n = nrow(pos)
    @assert n == 6868 "expected 6868 positives at pin $ASOF, got $n"
    lon = Float64.(pos.centre_lon)
    lat = Float64.(pos.centre_lat)

    nr = length(RADII_KM)
    parents = [collect(1:n) for _ in 1:nr]
    ranks = [zeros(Int, n) for _ in 1:nr]

    println("linking ", n, " positives across ", RADII_KM, " km")
    @time for i in 1:n-1
        loni = lon[i]
        lati = lat[i]
        @inbounds for j in i+1:n
            d = haversine_km(loni, lati, lon[j], lat[j])
            for ridx in 1:nr
                d <= RADII_KM[ridx] && uf_union!(parents[ridx], ranks[ridx], i, j)
            end
        end
    end

    println("\n== components vs radius ==")
    results = [summarise("r=$(RADII_KM[k]) km", parents[k], lon, lat) for k in 1:nr]

    summary = Dict(
        "as_of" => ASOF,
        "n_positives" => n,
        "footprint_side_km" => SIDE_KM,
        "radii_km" => collect(RADII_KM),
        "by_radius" => results,
    )
    open(joinpath(outdir, "positives_region_sweep_$(ASOF).json"), "w") do io
        JSON3.pretty(io, JSON3.write(summary))
    end

    rad = collect(RADII_KM)
    ncl = Float64[r["n_components"] for r in results]
    nsg = Float64[r["n_singletons"] for r in results]
    dia = Float64[r["largest_cluster_diameter_km"] for r in results]
    lsz = Float64[r["size_max"] for r in results]

    fig = Figure(size = (900, 800))
    ax1 = Axis(fig[1, 1]; xscale = log10, xlabel = "link radius (km)",
        ylabel = "components", title = "Components vs radius, near-twin to basin (as-of $(ASOF))")
    scatterlines!(ax1, rad, ncl; label = "components")
    scatterlines!(ax1, rad, nsg; label = "singletons")
    vlines!(ax1, [SIDE_KM]; color = (:gray50, 0.7), linestyle = :dash, label = "footprint 20 km")
    axislegend(ax1; position = :rt)
    ax2 = Axis(fig[2, 1]; xscale = log10, xlabel = "link radius (km)",
        ylabel = "largest component", title = "Largest component vs radius")
    scatterlines!(ax2, rad, lsz; label = "size (n)")
    scatterlines!(ax2, rad, dia; label = "diameter (km)")
    vlines!(ax2, [SIDE_KM]; color = (:gray50, 0.7), linestyle = :dash)
    axislegend(ax2; position = :lt)
    save(joinpath(outdir, "positives_region_sweep_$(ASOF).png"), fig)

    for rk in MAP_RADII_KM
        idx = findfirst(==(rk), RADII_KM)
        blob_map(outdir, lon, lat, parents[idx], rk)
    end

    println("\nartefacts written to ", outdir)
end

main(ARGS[1], ARGS[2])
