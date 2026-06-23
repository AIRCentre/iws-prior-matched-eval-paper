# 2c stage 1b -- map the verified negatives, split into off-hotspot vs co-located
# (interior-overlapping a positive hotspot footprint, stage 1a), with the
# positives overlaid for reference. Diagnostic only; the negative-grouping scheme
# is read off this with Jay, not chosen here.
#
# usage: julia --project=<analysis env> plot_negatives.jl <manifest.csv> <colocated_ids.csv> <outdir>

using CSV, DataFrames, Statistics, JSON3
using CairoMakie, GeoMakie
CairoMakie.activate!()

const ASOF = "20260621T120557Z"

function main(manifest_path, colo_path, outdir)
    mkpath(outdir)

    df = CSV.read(manifest_path, DataFrame)
    @assert all(in(names(df)), ("serial_id", "label", "centre_lon", "centre_lat")) "manifest schema unexpected"

    neg = df[df.label .== 0, :]
    pos = df[df.label .== 1, :]
    @assert nrow(neg) == 126742 "expected 126742 negatives at pin $ASOF, got $(nrow(neg))"
    @assert nrow(pos) == 6868 "expected 6868 positives at pin $ASOF, got $(nrow(pos))"

    colo_ids = Set(CSV.read(colo_path, DataFrame).neg_id)
    is_colo = [sid in colo_ids for sid in neg.serial_id]
    ncolo = count(is_colo)
    println("negatives: ", nrow(neg), "  co-located: ", ncolo,
            "  off-hotspot: ", nrow(neg) - ncolo)

    offh = neg[.!is_colo, :]
    colo = neg[is_colo, :]

    # the spread question in numbers next to the picture: where do the
    # off-hotspot negatives sit, and how wide is their footprint
    summary = Dict(
        "as_of" => ASOF,
        "n_negatives" => nrow(neg),
        "n_colocated" => ncolo,
        "n_offhotspot" => nrow(offh),
        "offhotspot_lon_q" => quantile(Float64.(offh.centre_lon), [0.0, 0.25, 0.5, 0.75, 1.0]),
        "offhotspot_lat_q" => quantile(Float64.(offh.centre_lat), [0.0, 0.25, 0.5, 0.75, 1.0]),
    )
    open(joinpath(outdir, "negatives_map_summary_$(ASOF).json"), "w") do io
        JSON3.pretty(io, JSON3.write(summary))
    end

    # Natural Earth, 110m coastlines (shipped with GeoMakie). Off-hotspot drawn
    # first as a faint grey wash so density reads; co-located and positives on top.
    fig = Figure(size = (1400, 800))
    ga = GeoAxis(fig[1, 1]; dest = "+proj=natearth",
        title = "Verified negatives — off-hotspot vs co-located, positives overlaid (as-of $(ASOF))")
    lines!(ga, GeoMakie.coastlines(); color = (:gray30, 0.6), linewidth = 0.4)
    scatter!(ga, Float64.(offh.centre_lon), Float64.(offh.centre_lat);
        markersize = 2, color = (:gray50, 0.22), label = "negative, off-hotspot ($(nrow(offh)))")
    scatter!(ga, Float64.(colo.centre_lon), Float64.(colo.centre_lat);
        markersize = 3, color = (:dodgerblue, 0.5), label = "negative, co-located ($(ncolo))")
    scatter!(ga, Float64.(pos.centre_lon), Float64.(pos.centre_lat);
        markersize = 3, color = (:firebrick, 0.6), label = "positive ($(nrow(pos)))")
    axislegend(ga; position = :lb, framevisible = true)
    save(joinpath(outdir, "negatives_map_$(ASOF).png"), fig)
    println("artefacts written to ", outdir)
end

main(ARGS[1], ARGS[2], ARGS[3])
