# plot_hotspots.jl — views of the frozen leakage unit (D20). Reads the durable
# per-positive hotspot_id table and draws two maps: the grouping (largest hotspots
# coloured) and the positives that regroup between the axis-aligned square proxy
# and the true geometry. The proxy is recomputed here from the centroids so the
# csv stays the single source; the difference count should match the build's 375.
#
# usage: julia --project=<env> plot_hotspots.jl <positives_hotspot_id.csv> <outdir>

using CSV, DataFrames, JSON3
using CairoMakie, GeoMakie

CairoMakie.activate!()

const SIDE_KM = 20.0
const DEG_KM = 111.195
const TOPK = 20
const ASOF = "20260621T120557Z"

function local_offsets_km(lon1, lat1, lon2, lat2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    dlon > 180 && (dlon -= 360)
    dlon < -180 && (dlon += 360)
    latm = (lat1 + lat2) / 2
    return dlon * DEG_KM * cosd(latm), dlat * DEG_KM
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

# positives whose true component and proxy component disagree on membership
function differ_flags(a, b)
    n = length(a)
    af = Dict{Int,Set{Int}}()
    bf = Dict{Int,Set{Int}}()
    for i in 1:n
        push!(get!(af, a[i], Set{Int}()), b[i])
        push!(get!(bf, b[i], Set{Int}()), a[i])
    end
    return [length(af[a[i]]) > 1 || length(bf[b[i]]) > 1 for i in 1:n]
end

function main(csv_path, outdir)
    mkpath(outdir)
    df = CSV.read(csv_path, DataFrame; types = Dict(:start_time_utc => String))
    n = nrow(df)
    @assert n == 6868 "expected 6868 positives at pin $ASOF, got $n"
    hid = Int.(df.hotspot_id)
    lon = Float64.(df.centre_lon)
    lat = Float64.(df.centre_lat)

    # map 1: the grouping, largest hotspots coloured over a grey field
    sizes = Dict{Int,Int}()
    for h in hid
        sizes[h] = get(sizes, h, 0) + 1
    end
    ncomp = length(sizes)
    ranked = sort(collect(keys(sizes)); by = h -> sizes[h], rev = true)
    topk = ranked[1:min(TOPK, length(ranked))]
    cg = cgrad(:tab20)

    fig1 = Figure(size = (1200, 700))
    ga1 = GeoAxis(fig1[1, 1]; dest = "+proj=natearth",
        title = "Hotspots: true footprint overlap — $(ncomp) components, $(TOPK) largest coloured (as-of $(ASOF))")
    lines!(ga1, GeoMakie.coastlines(); color = (:gray30, 0.6), linewidth = 0.4)
    scatter!(ga1, lon, lat; markersize = 3, color = (:gray70, 0.3))
    for (k, h) in enumerate(topk)
        idx = findall(==(h), hid)
        scatter!(ga1, lon[idx], lat[idx]; markersize = 6, color = cg[(k - 0.5) / length(topk)])
    end
    save(joinpath(outdir, "positives_hotspot_map_$(ASOF).png"), fig1)

    # map 2: where the square proxy and the true geometry group differently
    pparent = collect(1:n)
    prnk = zeros(Int, n)
    @time for i in 1:n-1
        loni = lon[i]
        lati = lat[i]
        @inbounds for j in i+1:n
            de, dn = local_offsets_km(loni, lati, lon[j], lat[j])
            (abs(de) < SIDE_KM && abs(dn) < SIDE_KM) && uf_union!(pparent, prnk, i, j)
        end
    end
    phid = [uf_find(pparent, i) for i in 1:n]
    differ = differ_flags(hid, phid)
    hl = findall(differ)
    println("positives grouped differently true-vs-proxy: ", length(hl))

    fig2 = Figure(size = (1200, 700))
    ga2 = GeoAxis(fig2[1, 1]; dest = "+proj=natearth",
        title = "Regrouped by true geometry vs 20 km square proxy — $(length(hl)) positives (as-of $(ASOF))")
    lines!(ga2, GeoMakie.coastlines(); color = (:gray30, 0.6), linewidth = 0.4)
    scatter!(ga2, lon, lat; markersize = 3, color = (:gray70, 0.3))
    if !isempty(hl)
        scatter!(ga2, lon[hl], lat[hl]; markersize = 6, color = (:firebrick, 0.85))
    end
    save(joinpath(outdir, "positives_hotspot_proxydiff_map_$(ASOF).png"), fig2)

    println("wrote hotspot maps to ", outdir)
end

main(ARGS[1], ARGS[2])
