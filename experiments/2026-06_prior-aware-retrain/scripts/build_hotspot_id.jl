# build_hotspot_id.jl — union the true-footprint-overlap edges into the spatial
# leakage unit (D20) and emit per-positive hotspot_id, carrying start_time_utc so
# this one file is the input both to S4 and to the 2b temporal cut. Also rebuilds
# the axis-aligned 20 km square proxy from centroids to record how far the proxy
# (D20 Open) sat from the true geometry — to close the record, not to depend on it.
#
# usage: julia --project=<env> build_hotspot_id.jl <nodes.csv> <edges.csv> <outdir>

using CSV, DataFrames, Statistics, JSON3

const SIDE_KM = 20.0
const DEG_KM = 111.195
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

# component id per node, relabelled 1..K by ascending min serial_id so the ids
# are stable across runs rather than tied to union order
function components(parent, serial)
    n = length(parent)
    root = [uf_find(parent, i) for i in 1:n]
    minser = Dict{Int,Int}()
    for i in 1:n
        r = root[i]
        minser[r] = haskey(minser, r) ? min(minser[r], serial[i]) : serial[i]
    end
    order = sort(collect(keys(minser)); by = r -> minser[r])
    id_of = Dict(r => k for (k, r) in enumerate(order))
    return [id_of[root[i]] for i in 1:n], length(order)
end

# positives whose grouping is not identical under the two partitions: their
# true component spans more than one proxy component, or vice versa
function partition_diff(a::Vector{Int}, b::Vector{Int})
    n = length(a)
    af = Dict{Int,Set{Int}}()
    bf = Dict{Int,Set{Int}}()
    for i in 1:n
        push!(get!(af, a[i], Set{Int}()), b[i])
        push!(get!(bf, b[i], Set{Int}()), a[i])
    end
    return count(i -> length(af[a[i]]) > 1 || length(bf[b[i]]) > 1, 1:n)
end

function main(nodes_path, edges_path, outdir)
    mkpath(outdir)
    nodes = CSV.read(nodes_path, DataFrame; types = Dict(:start_time_utc => String))
    n = nrow(nodes)
    @assert n == 6868 "expected 6868 positives at pin $ASOF, got $n"
    serial = Int.(nodes.serial_id)
    stime = nodes.start_time_utc
    lon = Float64.(nodes.centre_lon)
    lat = Float64.(nodes.centre_lat)
    idx = Dict(serial[i] => i for i in 1:n)

    # true-geometry components from the PostGIS interiors-intersect edges
    parent = collect(1:n)
    rnk = zeros(Int, n)
    edges = CSV.read(edges_path, DataFrame)
    nedges = nrow(edges)
    for r in 1:nedges
        uf_union!(parent, rnk, idx[edges.a[r]], idx[edges.b[r]])
    end
    hid, ncomp = components(parent, serial)

    # axis-aligned 20 km square proxy rebuilt from centroids (D20 Open item)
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
    phid, pncomp = components(pparent, serial)

    sizes = Dict{Int,Int}()
    for h in hid
        sizes[h] = get(sizes, h, 0) + 1
    end
    sz = collect(values(sizes))
    nsg = count(==(1), sz)
    differ = partition_diff(hid, phid)

    println("true-geom components: ", ncomp, "  singletons: ", nsg,
        "  largest: ", maximum(sz), "  edges: ", nedges)
    println("proxy(20 km square) components: ", pncomp,
        "  positives grouped differently true-vs-proxy: ", differ)

    out = DataFrame(serial_id = serial, hotspot_id = hid, start_time_utc = stime,
        centre_lon = lon, centre_lat = lat)
    sort!(out, [:hotspot_id, :serial_id])
    CSV.write(joinpath(outdir, "positives_hotspot_id_$(ASOF).csv"), out)

    summary = Dict(
        "as_of" => ASOF,
        "leakage_unit" => "true footprint interior overlap (ST_Intersects AND NOT ST_Touches), D20",
        "n_positives" => n,
        "n_edges" => nedges,
        "n_components" => ncomp,
        "n_singletons" => nsg,
        "size_max" => maximum(sz),
        "size_p50" => quantile(sz, 0.50),
        "size_p90" => quantile(sz, 0.90),
        "size_p99" => quantile(sz, 0.99),
        "proxy_square_n_components" => pncomp,
        "positives_differ_true_vs_proxy" => differ,
    )
    open(joinpath(outdir, "positives_hotspot_summary_$(ASOF).json"), "w") do io
        JSON3.pretty(io, JSON3.write(summary))
    end
    println("\nwrote per-positive hotspot_id and summary to ", outdir)
end

main(ARGS[1], ARGS[2], ARGS[3])
