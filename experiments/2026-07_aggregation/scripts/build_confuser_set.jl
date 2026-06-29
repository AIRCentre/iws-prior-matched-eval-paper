#!/usr/bin/env julia
# build_confuser_set.jl - AH3 prerequisite (iws-12, D42/D37). Freezes the confuser-negative
# dev serial set the suppression read scores against, pinned BEFORE the read so it is
# geometry-derived rather than picked from a gallery (PLAN critique #7). Two parts:
#
#   footprint set - dev negatives within R_KM great-circle of either documented confuser
#     site centre (152.84E and 153.07E, the banded Antarctic look-alikes; confuser_sites.md,
#     D37). R is sub-vignette (scenes span ~12 km) yet far inside the 17.5 km between the two
#     sites and the 72 km to the nearest other negative, so it takes every 12-day-repeat pass
#     at a site and cannot reach a neighbouring scene's centroid. Site A is anchored on the
#     three firing serials pinned in fp_core_geography.jl (its centre is their centroid) and
#     the build asserts they come back; site B is its single documented dev pass.
#   irreducible core - the dev negatives every factorial cell at every seed gets wrong at its
#     own recall-0.80 operating point, via the committed error_sets/core (phase0_sets.jl), the
#     same walk fp_core_geography.jl makes; the FP-reproduction wobble guard pins it.
#
# Dev only, CPU, no GPU. Writes results/confuser_set_<pin>.csv (serial_id, in_footprint,
# footprint_site, in_core) and a provenance sidecar; the values live here, decisions.md keeps
# only the pointer.
#
#   julia --project=<iter3 analysis> build_confuser_set.jl

using CSV, DataFrames, JSON3, Statistics, Dates

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))                       # 2026-07_aggregation
const ROOT = normpath(joinpath(EXP3, "..", ".."))                 # lab repo root
const EXP1 = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")
const EXP2 = joinpath(ROOT, "experiments", "2026-07_architecture")
const PIN  = "20260621T120557Z"

include(joinpath(EXP2, "scripts", "phase0_sets.jl"))              # error_sets, core

const COORDS  = joinpath(EXP2, "results", "dev_coords_$(PIN).csv")
const RUNS1   = joinpath(EXP1, "results", "runs")                 # the factorial (core base)
const OUTCSV  = joinpath(EXP3, "results", "confuser_set_$(PIN).csv")
const OUTJSON = joinpath(EXP3, "results", "confuser_set_$(PIN).provenance.json")

const CELLS = ["A", "C", "D", "E"]
const SEEDS = [11, 23, 41, 59, 83]
const R_KM  = 5.0

# the 152.84E firing serials (fp_core_geography.jl / confuser_sites.md); site A's anchor
const SITE_A_ANCHORS = [321996, 1380174, 1489100]
# the 153.07E footprint centre, the documented single dev pass (confuser_sites.pdf). Given
# the 72 km isolation the selection is insensitive to this to within tens of km.
const SITE_B_CENTRE = (lon = 153.0666, lat = -68.3673)

function haversine(lo1, la1, lo2, la2)
    R = 6371.0
    φ1, φ2 = deg2rad(la1), deg2rad(la2)
    dφ = deg2rad(la2 - la1); dλ = deg2rad(lo2 - lo1)
    a = sin(dφ / 2)^2 + cos(φ1) * cos(φ2) * sin(dλ / 2)^2
    return 2R * asin(min(1.0, sqrt(a)))
end

# serials whose centre lies within R km of (clon, clat)
function select_within(clon, clat, serials, lons, lats, R)
    out = Int[]
    @inbounds for i in eachindex(serials)
        haversine(clon, clat, lons[i], lats[i]) <= R && push!(out, Int(serials[i]))
    end
    return out
end

# the irreducible FP core over the factorial runs, with the FP-reproduction guard
function load_core()
    metrics = CSV.read(joinpath(RUNS1, "metrics.csv"), DataFrame)
    dev = metrics[metrics.split .== "dev", :]
    sets = Set{Int}[]
    wobble = 0
    for c in CELLS, s in SEEDS
        row = dev[(dev.cell .== c) .& (dev.seed .== s), :]
        nrow(row) == 1 || error("metrics.csv: expected one dev row for $c seed $s")
        df = CSV.read(joinpath(RUNS1, "$(c)_seed$(s)", "scores_dev.csv"), DataFrame)
        es = error_sets(df.serial_id, df.score, df.label, row.threshold[1])
        push!(sets, es.fp)
        wobble = max(wobble, abs(es.n_fp - row.fp[1]))
    end
    wobble <= 2 || error("FP reproduction off by $wobble (> 2) - join error, not rounding")
    return core(sets), wobble
end

function main()
    coords = CSV.read(COORDS, DataFrame)
    neg = coords[coords.label .== 0, :]
    serials = neg.serial_id
    lons = Float64.(neg.centre_lon); lats = Float64.(neg.centre_lat)

    arows = coords[in.(coords.serial_id, Ref(Set(SITE_A_ANCHORS))), :]
    nrow(arows) == length(SITE_A_ANCHORS) ||
        error("expected $(length(SITE_A_ANCHORS)) anchor rows, got $(nrow(arows))")
    a_lon = mean(Float64.(arows.centre_lon)); a_lat = mean(Float64.(arows.centre_lat))

    fp_a = select_within(a_lon, a_lat, serials, lons, lats, R_KM)
    fp_b = select_within(SITE_B_CENTRE.lon, SITE_B_CENTRE.lat, serials, lons, lats, R_KM)

    issetequal(fp_a, SITE_A_ANCHORS) ||
        error("site A footprint $(sort(fp_a)) != anchors $(sort(SITE_A_ANCHORS))")
    length(fp_b) == 1 || error("site B footprint expected one pass, got $(sort(fp_b))")
    isempty(intersect(fp_a, fp_b)) || error("the two site footprints overlap at R=$R_KM km")

    hard_core, wobble = load_core()
    issubset(Set(SITE_A_ANCHORS), hard_core) ||
        error("a firing anchor is not in the irreducible core")
    length(hard_core) == 40 || @warn "core size differs from D37's 40" n = length(hard_core)

    footprint = vcat([(s, "152.84E") for s in sort(fp_a)], [(s, "153.07E") for s in sort(fp_b)])
    fset = Set(s for (s, _) in footprint)
    site_of = Dict(s => site for (s, site) in footprint)
    allser = sort(collect(union(fset, hard_core)))
    rows = [(serial_id = s, in_footprint = s in fset,
             footprint_site = get(site_of, s, ""), in_core = s in hard_core) for s in allser]
    CSV.write(OUTCSV, DataFrame(rows))

    sha = try readchomp(`git -C $ROOT rev-parse --short HEAD`) catch; "unknown" end
    prov = (pin = PIN, generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
            generator = "scripts/build_confuser_set.jl", harness_sha = sha, radius_km = R_KM,
            site_A = (centre_lon = a_lon, centre_lat = a_lat,
                      anchors = SITE_A_ANCHORS, members = sort(fp_a)),
            site_B = (centre_lon = SITE_B_CENTRE.lon, centre_lat = SITE_B_CENTRE.lat,
                      members = sort(fp_b)),
            core = (n = length(hard_core), fp_wobble = wobble),
            coords = basename(COORDS), factorial_runs = relpath(RUNS1, ROOT))
    open(OUTJSON, "w") do io; JSON3.pretty(io, prov) end

    @info "confuser set" footprint = length(fset) core = length(hard_core) total = length(allser) wobble
    println("site A (152.84E): ", sort(fp_a), "  all in core: ", issubset(Set(fp_a), hard_core))
    println("site B (153.07E): ", sort(fp_b), "  in core: ", first(fp_b) in hard_core)
    println("core n = ", length(hard_core), " (D37 expects 40); FP wobble ", wobble)
    println("wrote ", relpath(OUTCSV, ROOT))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
