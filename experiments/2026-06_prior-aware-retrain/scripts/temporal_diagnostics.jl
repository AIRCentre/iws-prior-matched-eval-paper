# S3 stage 2b — within-hotspot temporal structure of the verified positives,
# diagnostic only. Reads the frozen footprint-overlap hotspot table (D20), and
# for the scenes sharing a hotspot asks how their acquisition times sit: the
# nearest-in-time neighbour per scene (the temporal twin of 2a's spatial 1-NN),
# a window sweep that cuts each hotspot into near-twin sub-clusters at a gap
# threshold, and the per-hotspot recurrence/dominance/span stats S4 weights on.
# No window and no linkage rule are chosen here — that comes off these artefacts,
# with Jay, exactly as the spatial unit did.
#
# usage: julia --project=<analysis env> temporal_diagnostics.jl <hotspot_id.csv> <outdir>

using CSV, DataFrames, Statistics, JSON3, Dates
using CairoMakie
CairoMakie.activate!()

const ASOF = "20260621T120557Z"
const SEC_PER_DAY = 86400.0

# (label, window in days), log-spaced from an hour to a year. The grid is for
# reading where near-twin clusters fuse, not a menu to pick the window from.
const WINDOWS = [
    ("1h", 1 / 24), ("3h", 3 / 24), ("6h", 6 / 24), ("12h", 12 / 24),
    ("1d", 1.0), ("2d", 2.0), ("3d", 3.0), ("6d", 6.0),
    ("12d", 12.0), ("24d", 24.0), ("60d", 60.0), ("180d", 180.0), ("365d", 365.0),
]
const TOPN = (10, 20, 50)

# Postgres timestamptz text, always +00 here; the sub-second tail varies and
# doesn't matter at the hour-and-up scale we read, so take the second-resolution
# prefix (first 19 chars) and let Dates handle the calendar arithmetic.
const TSFMT = DateFormat("yyyy-mm-dd HH:MM:SS")
parse_utc(s::AbstractString) = datetime2unix(DateTime(first(s, 19), TSFMT))

function selfcheck()
    t0 = parse_utc("2023-01-05 15:12:46.092853+00")
    t1 = parse_utc("2023-01-17 15:12:46+00")            # +12 days exactly
    @assert abs((t1 - t0) / SEC_PER_DAY - 12.0) < 1e-6
    @assert parse_utc("2026-06-19 07:40:26+00") > t0
end

# nearest other scene in time within one hotspot, off the sorted times (s). 1-D,
# so the nearest neighbour is the smaller of the two adjacent gaps.
function nn_gaps_days(t_sorted::Vector{Float64})
    m = length(t_sorted)
    m < 2 && return Float64[]
    g = Vector{Float64}(undef, m)
    for i in 1:m
        lo = i > 1 ? t_sorted[i] - t_sorted[i-1] : Inf
        hi = i < m ? t_sorted[i+1] - t_sorted[i] : Inf
        g[i] = min(lo, hi) / SEC_PER_DAY
    end
    return g
end

# single-linkage gap cut: walk the sorted times, start a new sub-cluster wherever
# the consecutive gap exceeds W. Returns each sub-cluster's size and time span.
function gapcut(t_sorted::Vector{Float64}, w_days::Float64)
    m = length(t_sorted)
    m == 0 && return (Int[], Float64[])
    w = w_days * SEC_PER_DAY
    sizes = Int[]
    spans = Float64[]
    cstart = 1
    for i in 2:m
        if t_sorted[i] - t_sorted[i-1] > w
            push!(sizes, i - cstart)
            push!(spans, (t_sorted[i-1] - t_sorted[cstart]) / SEC_PER_DAY)
            cstart = i
        end
    end
    push!(sizes, m - cstart + 1)
    push!(spans, (t_sorted[m] - t_sorted[cstart]) / SEC_PER_DAY)
    return (sizes, spans)
end

function main(csv_path, outdir)
    selfcheck()
    mkpath(outdir)

    df = CSV.read(csv_path, DataFrame; types = Dict(:start_time_utc => String))
    cols = names(df)
    for c in ("hotspot_id", "start_time_utc")
        @assert c in cols "table missing :$c"
    end
    n = nrow(df)
    @assert n == 6868 "expected 6868 positives at pin $ASOF, got $n"

    df.t = parse_utc.(df.start_time_utc)

    # acquisition times per hotspot, each sorted ascending
    times = Dict{Int,Vector{Float64}}()
    for r in eachrow(df)
        push!(get!(times, r.hotspot_id, Float64[]), r.t)
    end
    for v in values(times)
        sort!(v)
    end

    hsizes = [length(v) for v in values(times)]
    nhot = length(times)
    nsingle = count(==(1), hsizes)
    multi = [v for v in values(times) if length(v) > 1]
    println("hotspots: ", nhot, "  singletons: ", nsingle,
        "  multi-member: ", length(multi))

    # instrument 1 — within-hotspot temporal 1-NN
    allnn = reduce(vcat, (nn_gaps_days(v) for v in multi); init = Float64[])
    nsub1h = count(<(1 / 24), allnn)            # under an hour, effectively simultaneous
    probs = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99, 1.0]
    println("within-hotspot 1-NN gaps: ", length(allnn),
        "  under 1h: ", nsub1h,
        "  median days: ", round(median(allnn); digits = 3))

    # instrument 2 — window sweep
    sweep = Vector{Dict{String,Any}}()
    for (lbl, w) in WINDOWS
        sizes = Int[]
        spans = Float64[]
        for v in values(times)
            s, sp = gapcut(v, w)
            append!(sizes, s)
            append!(spans, sp)
        end
        big = argmax(sizes)
        push!(sweep, Dict(
            "window" => lbl,
            "window_days" => w,
            "n_clusters" => length(sizes),
            "n_singletons" => count(==(1), sizes),
            "largest_size" => sizes[big],
            "largest_span_days" => spans[big],
        ))
        println("W=", rpad(lbl, 5), " clusters=", length(sizes),
            " singletons=", count(==(1), sizes),
            " largest=", sizes[big], " (span ", round(spans[big]; digits = 1), " d)")
    end

    # S4 weighting inputs, on the D20 grouping
    sizes_sorted = sort(hsizes; rev = true)
    cum = cumsum(sizes_sorted)
    topshare = Dict("top$(k)_share" => cum[min(k, nhot)] / n for k in TOPN)
    spans_days = [(v[end] - v[1]) / SEC_PER_DAY for v in multi]

    summary = Dict(
        "as_of" => ASOF,
        "leakage_unit" => "true footprint interior overlap (D20)",
        "n_positives" => n,
        "n_hotspots" => nhot,
        "n_singletons" => nsingle,
        "singleton_fraction" => nsingle / nhot,
        "hotspot_size" => Dict(
            "max" => maximum(hsizes), "p50" => quantile(hsizes, 0.50),
            "p90" => quantile(hsizes, 0.90), "p99" => quantile(hsizes, 0.99),
        ),
        "top_n_share" => topshare,
        "within_hotspot_nn_gap_days" => Dict(
            "n" => length(allnn), "under_1h" => nsub1h,
            "quantile_probs" => probs, "quantiles" => quantile(allnn, probs),
            "mean" => mean(allnn),
        ),
        "within_hotspot_span_days" => Dict(
            "n" => length(spans_days),
            "quantile_probs" => probs, "quantiles" => quantile(spans_days, probs),
        ),
        "window_sweep" => sweep,
    )
    open(joinpath(outdir, "positives_temporal_summary_$(ASOF).json"), "w") do io
        JSON3.pretty(io, JSON3.write(summary))
    end

    # within-hotspot 1-NN gap, log10 days. A mode at the repeat cadence standing
    # clear of the long-gap continuum is the near-twin signature; the dashed lines
    # mark the 6 d (dual-constellation) and 12 d (single-satellite) exact repeats.
    nnpos = filter(>(0.0), allnn)
    fig1 = Figure(size = (900, 600))
    ax1 = Axis(fig1[1, 1]; xlabel = "log10(within-hotspot 1-NN gap / days)",
        ylabel = "count",
        title = "Within-hotspot nearest-in-time gap — positives (as-of $(ASOF))")
    hist!(ax1, log10.(nnpos); bins = 60)
    vlines!(ax1, [log10(6.0)]; color = (:gray50, 0.8), linestyle = :dash, label = "6 d")
    vlines!(ax1, [log10(12.0)]; color = (:gray20, 0.8), linestyle = :dot, label = "12 d")
    axislegend(ax1; position = :rt)
    save(joinpath(outdir, "positives_temporal_nn_hist_$(ASOF).png"), fig1)

    # window sweep: clusters + largest-cluster span vs W. The span panel is the
    # chaining detector — where it runs away, single-linkage has fused a steadily
    # sampled hotspot into one false near-twin, the temporal echo of the coastal
    # smear in space.
    wdays = Float64[s["window_days"] for s in sweep]
    ncl = Float64[s["n_clusters"] for s in sweep]
    nsg = Float64[s["n_singletons"] for s in sweep]
    lspan = Float64[s["largest_span_days"] for s in sweep]
    lspan = map(x -> x <= 0 ? 0.01 : x, lspan)
    fig2 = Figure(size = (900, 800))
    ax2 = Axis(fig2[1, 1]; xscale = log10, xlabel = "window W (days)",
        ylabel = "near-twin clusters",
        title = "Near-twin clusters vs window (as-of $(ASOF))")
    scatterlines!(ax2, wdays, ncl; label = "clusters")
    scatterlines!(ax2, wdays, nsg; label = "singletons")
    axislegend(ax2; position = :rt)
    ax3 = Axis(fig2[2, 1]; xscale = log10, yscale = log10,
        xlabel = "window W (days)", ylabel = "largest cluster span (days)",
        title = "Largest near-twin cluster span vs window — chaining detector")
    scatterlines!(ax3, wdays, lspan)
    save(joinpath(outdir, "positives_temporal_sweep_$(ASOF).png"), fig2)

    println("\nartefacts written to ", outdir)
end

main(ARGS[1], ARGS[2])
