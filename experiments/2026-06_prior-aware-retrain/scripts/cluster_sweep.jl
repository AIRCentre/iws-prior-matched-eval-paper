# S3 stage 2a (close) — connected-components hotspot clustering of the verified
# positives across a small radius sweep. The k-distance diagnostic showed a
# grouping distance exists and roughly where; this forms the actual groups and
# tests whether 10 km sits on the safe side of transitive merging or whether the
# largest cluster runs away into a basin. It also produces the hotspot grouping
# S4's dominance weighting will consume.
#
# Two positives are linked when they are within r; a cluster is a connected
# component of that graph, so membership chains transitively — which is exactly
# the property a per-point k-NN distance cannot reveal.
#
# usage: julia --project=<analysis env> cluster_sweep.jl <manifest.csv> <outdir>

using CSV, DataFrames, Statistics, JSON3
using CairoMakie
CairoMakie.activate!()

const R_EARTH_KM = 6371.0
const RADII_KM = (2.0, 5.0, 10.0, 15.0)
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

# weighted union-find, path-compressed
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

# greatest great-circle distance between any two members — how far the cluster
# actually reaches across the globe
function cluster_diameter(lon, lat, members)
    m = length(members)
    m <= 1 && return 0.0
    dmax = 0.0
    @inbounds for a in 1:m-1, b in a+1:m
        i = members[a]
        j = members[b]
        d = haversine_km(lon[i], lat[i], lon[j], lat[j])
        d > dmax && (dmax = d)
    end
    return dmax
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

    # one pass over the upper triangle, every radius applied to the same distance
    println("linking ", n, " positives across radii ", RADII_KM, " km")
    @time for i in 1:n-1
        @inbounds for j in i+1:n
            d = haversine_km(lon[i], lat[i], lon[j], lat[j])
            for ridx in 1:nr
                if d <= RADII_KM[ridx]
                    uf_union!(parents[ridx], ranks[ridx], i, j)
                end
            end
        end
    end

    results = Vector{Any}(undef, nr)
    for ridx in 1:nr
        parent = parents[ridx]
        roots = [uf_find(parent, x) for x in 1:n]
        bycluster = Dict{Int,Vector{Int}}()
        for (x, r) in enumerate(roots)
            push!(get!(bycluster, r, Int[]), x)
        end
        clusters = collect(values(bycluster))
        sizes = length.(clusters)
        order = sortperm(sizes; rev = true)
        sizes_sorted = sizes[order]
        largest = clusters[order[1]]
        diam = cluster_diameter(lon, lat, largest)
        rec = Dict(
            "radius_km" => RADII_KM[ridx],
            "n_clusters" => length(clusters),
            "n_singletons" => count(==(1), sizes),
            "size_max" => sizes_sorted[1],
            "size_p50" => quantile(sizes, 0.50),
            "size_p90" => quantile(sizes, 0.90),
            "size_p99" => quantile(sizes, 0.99),
            "top5_sizes" => sizes_sorted[1:min(5, length(sizes_sorted))],
            "largest_cluster_n" => length(largest),
            "largest_cluster_diameter_km" => diam,
        )
        results[ridx] = rec
        println("r=", RADII_KM[ridx], " km  clusters=", length(clusters),
            "  singletons=", count(==(1), sizes), "  max_size=", sizes_sorted[1],
            "  largest_diam_km=", round(diam; digits = 1))
    end

    summary = Dict(
        "as_of" => ASOF,
        "n_positives" => n,
        "earth_radius_km" => R_EARTH_KM,
        "radii_km" => collect(RADII_KM),
        "by_radius" => results,
    )
    open(joinpath(outdir, "positives_cluster_sweep_$(ASOF).json"), "w") do io
        JSON3.pretty(io, JSON3.write(summary))
    end

    rad = collect(RADII_KM)
    ncl = Float64[r["n_clusters"] for r in results]
    nsg = Float64[r["n_singletons"] for r in results]
    diam = Float64[r["largest_cluster_diameter_km"] for r in results]
    lsz = Float64[r["largest_cluster_n"] for r in results]

    fig = Figure(size = (900, 800))
    ax1 = Axis(fig[1, 1]; xlabel = "radius (km)", ylabel = "largest cluster",
        title = "Runaway-merge check — largest cluster vs radius (as-of $(ASOF))")
    scatterlines!(ax1, rad, diam; label = "diameter (km)")
    scatterlines!(ax1, rad, lsz; label = "size (n)")
    axislegend(ax1; position = :lt)
    ax2 = Axis(fig[2, 1]; xlabel = "radius (km)", ylabel = "count",
        title = "Cluster and singleton counts vs radius")
    scatterlines!(ax2, rad, ncl; label = "clusters")
    scatterlines!(ax2, rad, nsg; label = "singletons")
    axislegend(ax2; position = :rt)
    save(joinpath(outdir, "positives_cluster_sweep_$(ASOF).png"), fig)

    println("artefacts written to ", outdir)
end

main(ARGS[1], ARGS[2])
