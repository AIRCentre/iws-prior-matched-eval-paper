# Fig 1 — operational over-firing and the threshold sweep, migrated to figures_to_manuscript/.
#
# Both operational models' precision, recall, F1 and validator load (false positives) against
# the decision threshold: what the cheapest lever — moving the operating point on the current
# curve — buys, and where it stops. The current model (20260602-01) carries the decision and is
# drawn solid; the retired Apr–Jun model (20260408T131223) sits behind it, dashed, so the two
# survive greyscale. The 0.75–0.85 high-value zone is shaded, 0.80 is marked on the current
# model, and the F1 panel carries the 0.95 target so the gap a threshold cannot close stays
# visible.
#
# Reads the frozen sweep CSV committed beside this script in data/ (as-of 2026-06-17, a frozen
# webtop DB sweep). Descriptive title lives in the caption, not the figure (Copernicus; D60).
#
# usage: julia --project=. threshold_sweep_both-models.jl [--outdir DIR]

using CSV, DataFrames
using CairoMakie
CairoMakie.activate!()

const DATA_DIR = joinpath(@__DIR__, "data")

function sweep_csv()
    files = filter(f -> startswith(f, "sweep_both-models_") && endswith(f, ".csv"), readdir(DATA_DIR))
    length(files) == 1 || error("expected exactly one sweep_both-models_*.csv in $DATA_DIR, found $(length(files))")
    joinpath(DATA_DIR, only(files))
end

function parse_outdir(args)
    i = findfirst(==("--outdir"), args)
    i !== nothing && i < length(args) ? args[i + 1] : @__DIR__
end

const OUTDIR = parse_outdir(ARGS)

# ColorBrewer RdBu endpoints (FIGURES.md). Current model carries the decision — blue, solid,
# on top; the retired one sits behind in red, dashed.
const BLUE = RGBf(0.129, 0.400, 0.674)   # #2166ac
const RED  = RGBf(0.839, 0.376, 0.302)   # #d6604d
const GREY = (:grey60, 0.5)              # reference lines (FIGURES.md)

const CURRENT = "20260602-01"
const RETIRED = "20260408T131223"
const PERIOD_LABEL = Dict(CURRENT => "Jun 2026– (current)", RETIRED => "Apr–Jun 2026")
# retired first so the current model draws on top; the legend is reversed to lead with current
const MODEL_STYLE = [(RETIRED, RED, :dash), (CURRENT, BLUE, :solid)]

function build_figure(df)
    zone = (0.75, 0.85)
    op   = 0.80

    fig = Figure(size = (880, 640))

    specs = [
        ((1, 1), :precision, "precision",       "Precision",                        "TP / (TP + FP)"),
        ((1, 2), :recall,    "recall",          "Recall",                           "TP / (TP + FN)"),
        ((2, 1), :f1,        "F1",              "F1",                               "2PR / (P + R)"),
        ((2, 2), :fp,        "false positives", "Validator load (false positives)", ""),
    ]

    handles, labels = nothing, nothing
    for (pos, col, ylab, title, formula) in specs
        ax = Axis(fig[pos...]; xlabel = "threshold", ylabel = ylab, title = title,
                  subtitle = formula)
        vspan!(ax, zone[1], zone[2]; color = (:grey70, 0.15))
        vlines!(ax, [op]; color = GREY, linestyle = :dash, linewidth = 0.8)

        hs, ls = Any[], String[]
        for (mv, colour, style) in MODEL_STYLE
            sub = sort(df[df.model_version .== mv, :], :threshold)
            push!(hs, lines!(ax, sub.threshold, sub[!, col];
                             color = colour, linestyle = style, linewidth = 1.5))
            push!(ls, PERIOD_LABEL[mv])
        end

        if col === :f1
            hlines!(ax, [0.95]; color = GREY, linestyle = :dash, linewidth = 0.8)
            text!(ax, 0.505, 0.95; text = "target 0.95", align = (:left, :bottom),
                  color = :grey40, fontsize = 8.5)
        end

        # mark the 0.80 candidate on the current model where the panel is a rate
        if col in (:precision, :recall, :f1)
            row = df[(df.model_version .== CURRENT) .& (abs.(df.threshold .- op) .< 1e-6), :]
            if nrow(row) == 1
                y = row[1, col]
                scatter!(ax, [op], [y]; color = BLUE, markersize = 8)
                text!(ax, op + 0.008, y; text = string(round(y; digits = 2)),
                      align = (:left, :center), color = BLUE, fontsize = 8.5)
            end
        end

        handles === nothing && (handles = hs; labels = ls)
    end

    Legend(fig[3, 1:2], reverse(handles), reverse(labels); orientation = :horizontal,
           framevisible = true, framewidth = 0.6, labelsize = 8.5, colgap = 18,
           padding = (8, 8, 4, 4))
    rowgap!(fig.layout, 8)
    resize_to_layout!(fig)
    fig
end

function main()
    set_theme!(Theme(fontsize = 10,
        Axis = (xlabelsize = 11, ylabelsize = 11, xticklabelsize = 9, yticklabelsize = 9,
                titlesize = 12, subtitlesize = 9, spinewidth = 0.8,
                xtickwidth = 0.6, ytickwidth = 0.6)))

    csv = sweep_csv()
    df  = CSV.read(csv, DataFrame; types = Dict("model_version" => String))

    fig = build_figure(df)

    mkpath(OUTDIR)
    pdf = joinpath(OUTDIR, "threshold_sweep_both-models.pdf")
    png = joinpath(OUTDIR, "threshold_sweep_both-models.png")
    save(pdf, fig; pt_per_unit = 1)
    save(png, fig; px_per_unit = 3)
    @assert isfile(pdf) && isfile(png) "outputs not written"
    println("source: ", csv)
    println("wrote $pdf and $png")
end

main()
