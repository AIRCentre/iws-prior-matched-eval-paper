# sim_sample.jl — estimate the near-duplicate rate by sampling.
#
# The census showed ~80% of dev/lockbox scenes sit at a site that also appears in
# training. That is exposure, not leakage: it only inflates a metric where the
# cross-split scenes are actually near-duplicates. This samples three groups and reads
# the structural-similarity distribution off them, so the near-duplicate threshold comes
# from the data rather than a guess:
#   dev_train      — a dev scene paired with a train scene at the same ~6 km site
#   lockbox_train  — same, lockbox vs train
#   control        — two scenes at DIFFERENT sites (the null: unrelated SAR vignettes)
#
# Similarity is speckle-suppressed: each vignette is downsampled to a coarse grid (the
# averaging kills the per-acquisition speckle that dominates raw pixels — raw corr was
# 0.45 on a pair that is 0.98 in structure), then Pearson-correlated. Same-site pairs are
# also binned by time-gap, the mechanism: recurrence is tight at the 12-day repeat and
# decays over months.
#
# Runs under the contract env (Images is there); the flat manifests are parsed by hand so
# we need no CSV/DataFrames. Inputs are webtop-local working data, not in git.

using Statistics, Random, Dates, Printf
using FileIO, Images, ImageTransformations

const MCLI = "/usr/local/bin/mcli"
const KEYS = ARGS[1]
const MANI = ARGS[2]
const TMP  = length(ARGS) >= 3 ? ARGS[3] : "/config/iws_work/simpix"
const NPER = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 200
const GRID = 0.05                          # ~6 km cells, matching the census
const SEED = 20260625

date_of(s3) = Date(match(r"-(\d{8})t", s3).captures[1], dateformat"yyyymmdd")

function load_tables()
    lon = Dict{Int,Float64}(); lat = Dict{Int,Float64}()
    open(MANI) do io
        readline(io)
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            s = parse(Int, f[1])
            lon[s] = parse(Float64, f[7]); lat[s] = parse(Float64, f[8])
        end
    end
    rows = NamedTuple[]
    open(KEYS) do io
        readline(io)
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(strip(line), ',')
            s = parse(Int, f[1])
            haskey(lon, s) || continue
            push!(rows, (serial = s, split = String(f[3]), s3 = String(f[4]),
                         cell = (round(Int, lat[s] / GRID), round(Int, lon[s] / GRID))))
        end
    end
    return rows
end

# coarse, speckle-suppressed fingerprint at two scales; each scene downloaded once
const CACHE = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
function fingerprint(s3)
    haskey(CACHE, s3) && return CACHE[s3]
    base = joinpath(TMP, replace(s3, "/" => "_"))
    fp = try
        isfile(base) || run(pipeline(`$MCLI cp $("iws/iws/" * s3) $base`, stdout = devnull, stderr = devnull))
        img = Float64.(Gray.(load(base)))
        (vec(imresize(img, (32, 32))), vec(imresize(img, (64, 64))))
    catch
        (Float64[], Float64[])              # unreadable/missing — skip this scene
    finally
        rm(base; force = true)
    end
    CACHE[s3] = fp
    return fp
end

scor(a, b) = (std(a) ≈ 0 || std(b) ≈ 0) ? NaN : cor(a, b)

function similarity(s3a, s3b)
    a32, a64 = fingerprint(s3a); b32, b64 = fingerprint(s3b)
    (isempty(a32) || isempty(b32)) && return (NaN, NaN)
    return scor(a32, b32), scor(a64, b64)
end

function sample_pairs(rows)
    rng = MersenneTwister(SEED)
    bycell = Dict{Tuple{Int,Int},Vector{Int}}()
    for (i, r) in enumerate(rows); push!(get!(bycell, r.cell, Int[]), i); end
    idx_split(is, sp) = [i for i in is if rows[i].split == sp]

    pairs = NamedTuple[]
    function draw_cross(evsplit)
        elig = [c for (c, is) in bycell if !isempty(idx_split(is, evsplit)) && !isempty(idx_split(is, "train"))]
        n = 0
        while n < NPER && !isempty(elig)
            c  = elig[rand(rng, 1:length(elig))]
            ev = idx_split(bycell[c], evsplit); tr = idx_split(bycell[c], "train")
            ia = ev[rand(rng, 1:length(ev))]; ib = tr[rand(rng, 1:length(tr))]
            push!(pairs, (group = evsplit * "_train", ia = ia, ib = ib,
                          gap = abs((date_of(rows[ia].s3) - date_of(rows[ib].s3)).value)))
            n += 1
        end
    end
    draw_cross("dev"); draw_cross("lockbox")
    n = 0
    while n < NPER
        ia = rand(rng, 1:length(rows)); ib = rand(rng, 1:length(rows))
        rows[ia].cell == rows[ib].cell && continue
        push!(pairs, (group = "control", ia = ia, ib = ib, gap = -1))
        n += 1
    end
    return pairs
end

function main()
    mkpath(TMP)
    rows = load_tables()
    @printf("scenes with coords: %d\n", length(rows))
    pairs = sample_pairs(rows)

    res = NamedTuple[]
    open("/config/iws_work/sim_results.csv", "w") do io
        println(io, "group,gap,cor32,cor64")
        for (k, p) in enumerate(pairs)
            c32, c64 = similarity(rows[p.ia].s3, rows[p.ib].s3)
            push!(res, (group = p.group, gap = p.gap, cor32 = c32, cor64 = c64))
            println(io, "$(p.group),$(p.gap),$(c32),$(c64)")
            k % 50 == 0 && @printf("  %d/%d pairs\n", k, length(pairs))
        end
    end

    cors(g) = Float64[r.cor32 for r in res if r.group == g && !isnan(r.cor32)]
    qs(v) = isempty(v) ? "—" :
        @sprintf("min %.2f  q25 %.2f  med %.2f  q75 %.2f  q90 %.2f  max %.2f",
                 minimum(v), quantile(v, .25), median(v), quantile(v, .75), quantile(v, .9), maximum(v))
    frac(v, t) = isempty(v) ? "—" : @sprintf("%.0f%%", 100 * count(>=(t), v) / length(v))

    println("\n=== structural similarity (cor on 32x32 fingerprint) ===")
    for g in ("control", "dev_train", "lockbox_train")
        v = cors(g)
        println("\n[$g]  n=$(length(v))")
        println("  ", qs(v))
        println("  fraction >= : ", join(["$(t)->$(frac(v, t))" for t in (0.5, 0.6, 0.7, 0.8, 0.9)], "  "))
    end

    println("\n=== same-site similarity vs time-gap (median cor32) ===")
    for g in ("dev_train", "lockbox_train")
        println("[$g]")
        for (lo, hi, lab) in ((0, 16, "<=16 d"), (17, 90, "17-90 d"), (91, 365, "91-365 d"), (366, 10^6, ">365 d"))
            v = Float64[r.cor32 for r in res if r.group == g && !isnan(r.cor32) && lo <= r.gap <= hi]
            isempty(v) && continue
            @printf("  %-9s n=%-4d med %.2f  (>=0.8: %s)\n", lab, length(v), median(v), frac(v, 0.8))
        end
    end
    println("\nwrote /config/iws_work/sim_results.csv")
end

main()
