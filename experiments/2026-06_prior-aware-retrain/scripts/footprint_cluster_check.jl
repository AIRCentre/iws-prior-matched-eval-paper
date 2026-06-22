# Reopening S3 stage 2a — footprint-aware re-check of the hotspot grouping.
#
# 2a fixed the hotspot unit on a 5 km centroid link (D19), justified by an
# invariance sweep that stopped at 15 km. But the WV vignette footprint is
# 20x20 km, so two scenes can share most of their pixels with centroids as much
# as ~20 km apart (≈28 km corner to corner). The grouping was never tested at
# that scale, and a near-twin split across the train/test boundary leaks. This
# settles whether the 5 km call survives footprint overlap or has to be redone.
#
# Two reads against the same pinned manifest, positives only:
#   1. The centroid component sweep extended through footprint scale and past it
#      (2..40 km). Two 20 km footprints cannot touch once their centroids clear
#      the diagonal, ~28.3 km, whatever their orbit-heading rotation — so if the
#      cluster counts stay flat from 15 through 30 km, no overlapping pair is
#      being separated by 5 km, and the result is orientation-independent.
#   2. The footprint-overlap grouping itself: each scene a 20 km square on its
#      centroid, linked when squares overlap, at buffers 0/5/10 km (the buffer
#      stands in for wave displacement between acquisitions). b=0 is the unit;
#      5 and 10 are sensitivity only.
# Then how far the b=0 footprint grouping departs from the D19 5 km grouping.
#
# Diagnostic only — no per-positive ids emitted, no unit chosen here. Read with
# Jay, same as the radius.
#
# usage: julia --project=<analysis env> footprint_cluster_check.jl <manifest.csv> <outdir>

using CSV, DataFrames, Statistics, JSON3
using CairoMakie, GeoMakie
CairoMakie.activate!()

const R_EARTH_KM = 6371.0
const SIDE_KM = 20.0                      # WV vignette footprint, ESA WV user guide
const RADII_KM = (2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0)
const BUFFERS_KM = (0.0, 5.0, 10.0)
const DEG_KM = 111.195                    # km per degree, matches the haversine check below
const ASOF = "20260621T120557Z"

function haversine_km(lon1, lat1, lon2, lat2)
    φ1 = deg2rad(lat1)
    φ2 = deg2rad(lat2)
    dφ = φ2 - φ1
    dλ = deg2rad(lon2 - lon1)
    a = sin(dφ / 2)^2 + cos(φ1) * cos(φ2) * sin(dλ / 2)^2
    return 2 * R_EARTH_KM * asin(min(1.0, sqrt(a)))
end

# East/north offset in km on a local tangent — enough for the square-overlap
# test at these short ranges, and it keeps the footprint relation in the natural
# axes rather than a great-circle radius that ignores shape. Wrap the longitude
# difference so a pair straddling the antimeridian doesn't read as half a world
# apart (centre_lon is already wrap-corrected in the manifest; belt and braces).
function local_offsets_km(lon1, lat1, lon2, lat2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    dlon > 180 && (dlon -= 360)
    dlon < -180 && (dlon += 360)
    latm = (lat1 + lat2) / 2
    return dlon * DEG_KM * cosd(latm), dlat * DEG_KM
end

function selfcheck()
    @assert haversine_km(10.0, 45.0, 10.0, 45.0) == 0.0
    @assert abs(haversine_km(0.0, 0.0, 1.0, 0.0) - 111.195) < 0.01
    @assert abs(haversine_km(0.0, 0.0, 0.0, 90.0) - 10007.54) < 0.1
    # two 20 km squares share x-extent iff their centres are within one side
    # length: just inside and just outside that edge, east-west and north-south
    de, dn = local_offsets_km(0.0, 0.0, 19.0 / DEG_KM, 0.0)
    @assert abs(de) < SIDE_KM && abs(dn) < 1e-9
    de2, _ = local_offsets_km(0.0, 0.0, 21.0 / DEG_KM, 0.0)
    @assert abs(de2) > SIDE_KM
    _, dn3 = local_offsets_km(0.0, 0.0, 0.0, 19.0 / DEG_KM)
    @assert abs(dn3 - 19.0) < 1e-6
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

# roots, cluster member lists, sizes, and the largest cluster for one union-find
function dissolve(parent, lon, lat)
    n = length(parent)
    roots = [uf_find(parent, x) for x in 1:n]
    bycluster = Dict{Int,Vector{Int}}()
    for (x, r) in enumerate(roots)
        push!(get!(bycluster, r, Int[]), x)
    end
    clusters = collect(values(bycluster))
    sizes = length.(clusters)
    largest = clusters[argmax(sizes)]
    return roots, clusters, sizes, largest
end

function summarise(label, parent, lon, lat)
    _, clusters, sizes, largest = dissolve(parent, lon, lat)
    diam = cluster_diameter(lon, lat, largest)
    order = sort(sizes; rev = true)
    println(label, "  clusters=", length(clusters), "  singletons=", count(==(1), sizes),
        "  max_size=", order[1], "  largest_diam_km=", round(diam; digits = 2))
    return Dict(
        "n_clusters" => length(clusters),
        "n_singletons" => count(==(1), sizes),
        "size_max" => order[1],
        "size_p50" => quantile(sizes, 0.50),
        "size_p90" => quantile(sizes, 0.90),
        "size_p99" => quantile(sizes, 0.99),
        "top5_sizes" => order[1:min(5, length(order))],
        "largest_cluster_n" => length(largest),
        "largest_cluster_diameter_km" => diam,
    )
end

# how far one grouping departs from the D19 5 km grouping: footprint clusters
# that fuse two or more distinct 5 km clusters, the positives caught in them,
# and the worst single fusion
function compare_to_5km(roots_other, roots5)
    by = Dict{Int,Set{Int}}()
    sz = Dict{Int,Int}()
    for (i, r) in enumerate(roots_other)
        push!(get!(by, r, Set{Int}()), roots5[i])
        sz[r] = get(sz, r, 0) + 1
    end
    merging = [r for (r, s) in by if length(s) > 1]
    pos_in_merges = isempty(merging) ? 0 : sum(sz[r] for r in merging)
    max_span = isempty(by) ? 0 : maximum(length, values(by))
    return Dict(
        "n_merging_clusters" => length(merging),
        "positives_in_merges" => pos_in_merges,
        "max_5km_clusters_fused" => max_span,
    ), Set(merging)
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
    nb = length(BUFFERS_KM)
    parents_r = [collect(1:n) for _ in 1:nr]
    ranks_r = [zeros(Int, n) for _ in 1:nr]
    parents_f = [collect(1:n) for _ in 1:nb]
    ranks_f = [zeros(Int, n) for _ in 1:nb]

    println("linking ", n, " positives — centroid radii ", RADII_KM,
        " km, footprint buffers ", BUFFERS_KM, " km on a ", SIDE_KM, " km square")
    @time for i in 1:n-1
        loni = lon[i]
        lati = lat[i]
        @inbounds for j in i+1:n
            d = haversine_km(loni, lati, lon[j], lat[j])
            for ridx in 1:nr
                d <= RADII_KM[ridx] && uf_union!(parents_r[ridx], ranks_r[ridx], i, j)
            end
            de, dn = local_offsets_km(loni, lati, lon[j], lat[j])
            ade = abs(de)
            adn = abs(dn)
            for bidx in 1:nb
                t = SIDE_KM + BUFFERS_KM[bidx]
                (ade < t && adn < t) && uf_union!(parents_f[bidx], ranks_f[bidx], i, j)
            end
        end
    end

    println("\n== centroid sweep ==")
    radii_results = [summarise("r=$(RADII_KM[k]) km", parents_r[k], lon, lat) for k in 1:nr]

    println("\n== footprint overlap (20 km square) ==")
    fp_results = [summarise("b=$(BUFFERS_KM[k]) km", parents_f[k], lon, lat) for k in 1:nb]

    # the D19 grouping, to measure departures against
    r5 = findfirst(==(5.0), RADII_KM)
    roots5, _, _, _ = dissolve(parents_r[r5], lon, lat)

    println("\n== footprint vs 5 km centroid ==")
    compare_results = Vector{Any}(undef, nb)
    merged_members_b0 = Set{Int}()
    for bidx in 1:nb
        roots_b, _, _, _ = dissolve(parents_f[bidx], lon, lat)
        cmp, merging = compare_to_5km(roots_b, roots5)
        cmp["buffer_km"] = BUFFERS_KM[bidx]
        compare_results[bidx] = cmp
        println("b=", BUFFERS_KM[bidx], " km  merging_clusters=", cmp["n_merging_clusters"],
            "  positives_in_merges=", cmp["positives_in_merges"],
            "  worst_fusion=", cmp["max_5km_clusters_fused"])
        if BUFFERS_KM[bidx] == 0.0
            for (i, r) in enumerate(roots_b)
                r in merging && push!(merged_members_b0, i)
            end
        end
    end

    summary = Dict(
        "as_of" => ASOF,
        "n_positives" => n,
        "earth_radius_km" => R_EARTH_KM,
        "footprint_side_km" => SIDE_KM,
        "centroid_sweep" => Dict("radii_km" => collect(RADII_KM), "by_radius" => radii_results),
        "footprint_overlap" => Dict("buffers_km" => collect(BUFFERS_KM), "by_buffer" => fp_results),
        "comparison_vs_5km_centroid" => compare_results,
    )
    open(joinpath(outdir, "positives_footprint_check_$(ASOF).json"), "w") do io
        JSON3.pretty(io, JSON3.write(summary))
    end

    # extended sweep: the runaway-merge check, now carried through footprint scale
    rad = collect(RADII_KM)
    ncl = Float64[r["n_clusters"] for r in radii_results]
    nsg = Float64[r["n_singletons"] for r in radii_results]
    dia = Float64[r["largest_cluster_diameter_km"] for r in radii_results]
    lsz = Float64[r["largest_cluster_n"] for r in radii_results]

    fig1 = Figure(size = (900, 800))
    ax1 = Axis(fig1[1, 1]; xlabel = "centroid link radius (km)", ylabel = "largest cluster",
        title = "Largest cluster vs radius, through footprint scale (as-of $(ASOF))")
    scatterlines!(ax1, rad, dia; label = "diameter (km)")
    scatterlines!(ax1, rad, lsz; label = "size (n)")
    vlines!(ax1, [SIDE_KM]; color = (:gray50, 0.7), linestyle = :dash)
    axislegend(ax1; position = :lt)
    ax2 = Axis(fig1[2, 1]; xlabel = "centroid link radius (km)", ylabel = "count",
        title = "Cluster and singleton counts vs radius")
    scatterlines!(ax2, rad, ncl; label = "clusters")
    scatterlines!(ax2, rad, nsg; label = "singletons")
    vlines!(ax2, [SIDE_KM]; color = (:gray50, 0.7), linestyle = :dash)
    axislegend(ax2; position = :rt)
    save(joinpath(outdir, "positives_footprint_sweep_$(ASOF).png"), fig1)

    # where the footprint unit (b=0) fuses scenes the 5 km grouping kept apart —
    # an empty map is the clean result
    hl = collect(merged_members_b0)
    fig2 = Figure(size = (1200, 700))
    ga = GeoAxis(fig2[1, 1]; dest = "+proj=natearth",
        title = "Footprint(b=0) fusions of separate 5 km clusters — $(length(hl)) positives (as-of $(ASOF))")
    lines!(ga, GeoMakie.coastlines(); color = (:gray30, 0.6), linewidth = 0.4)
    scatter!(ga, lon, lat; markersize = 3, color = (:gray60, 0.4))
    if !isempty(hl)
        scatter!(ga, lon[hl], lat[hl]; markersize = 6, color = (:firebrick, 0.85))
    end
    save(joinpath(outdir, "positives_footprint_merge_map_$(ASOF).png"), fig2)

    println("\nartefacts written to ", outdir)
end

main(ARGS[1], ARGS[2])
