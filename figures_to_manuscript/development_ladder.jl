# Fig 4 — the development ladder: precision at the 0.80 recall floor climbing across
# the three promoted levers of the retrain cycle (data -> capacity -> aggregation).
# Each stage's promoted model carries forward as the next stage's baseline, so the
# spine is the chosen model as it developed; the rungs that were tried and not
# carried forward sit muted and named beneath it.
#
# Every plotted precision comes from a committed results artefact — the iteration-1
# factorial cell means, and the iteration-2/3 per-seed band tables — never from a
# handover or a decision note. Promotion is read from the committed *_contrasts
# tables, not assumed. CIs: iteration 1 carries the factorial's own reported
# interval; iterations 2/3 are the seed t-interval (5 seeds, t_4 = 2.776) over the
# band rows at the floor.
#
# usage: julia --project=. development_ladder.jl [--outdir DIR]

using CSV, DataFrames, Statistics
using CairoMakie
CairoMakie.activate!()

const RECALL_FLOOR = 0.8
const TCRIT_4 = 2.776   # t(4, 0.975); every band model has 5 seeds (asserted in the test)

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, "experiments", "2026-06_prior-aware-retrain",
                        "results", "factorial_cellmeans.csv")) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

function parse_outdir(args)
    i = findfirst(==("--outdir"), args)
    i !== nothing && i < length(args) ? args[i + 1] : @__DIR__
end

const REPO   = find_repo_root()
const ITER1  = joinpath(REPO, "experiments", "2026-06_prior-aware-retrain", "results")
const ITER2  = joinpath(REPO, "experiments", "2026-07_architecture", "results")
const ITER3  = joinpath(REPO, "experiments", "2026-07_aggregation", "results")
const OUTDIR = parse_outdir(ARGS)

# Okabe-Ito blue for the promoted spine; grey for the rungs left behind (FIGURES.md
# qualitative standard). Colour is not doing the work alone — the spine is filled and
# connected, the alternatives open and unlinked, so it survives greyscale.
const SPINE = RGBf(0.000, 0.447, 0.698)   # #0072B2 blue
const OTHER = RGBf(0.60, 0.60, 0.60)

# iteration 1: cell means at the recall floor, CIs as the factorial reported them
function data_cells()
    cm = CSV.read(joinpath(ITER1, "factorial_cellmeans.csv"), DataFrame)
    p  = cm[cm.metric .== "op_precision", :]
    Dict(r.cell => (mean = r.mean, lo = r.lo, hi = r.hi) for r in eachrow(p))
end

# iterations 2/3: mean + seed t-interval over the per-seed band rows at the floor
function band_point(df, model)
    v = df[(df.model .== model) .& isapprox.(df.recall_floor, RECALL_FLOOR; atol = 1e-6), :precision]
    n = length(v)
    m = mean(v)
    h = TCRIT_4 * std(v) / sqrt(n)
    (mean = m, lo = m - h, hi = m + h, n = n)
end

# alternatives spread left of the promoted point, each named with an angled tag below
# its marker so the near-equal pairs (m=3/m=4, attn/attn2) stay legible
function scatter_alts!(ax, x, items)
    k = length(items)
    offs = k == 1 ? [-0.24] : collect(range(-0.46, -0.06; length = k))
    for (o, (lab, pt)) in zip(offs, items)
        xx = x + o
        errorbars!(ax, [xx], [pt.mean], [pt.mean - pt.lo], [pt.hi - pt.mean];
                   color = OTHER, linewidth = 0.9, whiskerwidth = 5)
        scatter!(ax, [xx], [pt.mean]; color = :white, strokecolor = OTHER,
                 strokewidth = 1.2, markersize = 7)
        text!(ax, xx + 0.015, pt.lo - 0.004; text = lab, align = (:left, :top),
              rotation = -π / 4, fontsize = 7.5, color = OTHER)
    end
end

function main()
    set_theme!(Theme(fontsize = 10,
        Axis = (xlabelsize = 11, ylabelsize = 11, xticklabelsize = 9, yticklabelsize = 9,
                titlesize = 12, spinewidth = 0.8, xtickwidth = 0.6, ytickwidth = 0.6)))

    cells = data_cells()
    lad   = CSV.read(joinpath(ITER2, "ladder_band.csv"), DataFrame)
    cap   = CSV.read(joinpath(ITER2, "capacity_band.csv"), DataFrame)
    head  = CSV.read(joinpath(ITER3, "head_ladder_band.csv"), DataFrame)

    spine = [cells["D"], band_point(lad, "width"), band_point(head, "gem")]
    data_alts = [("A", cells["A"]), ("C", cells["C"]), ("E", cells["E"])]
    cap_alts  = [("dilated", band_point(lad, "dilated")), ("stride1", band_point(lad, "stride1")),
                 ("m=3", band_point(cap, "width3")), ("m=4", band_point(cap, "width4"))]
    agg_alts  = [("attn", band_point(head, "attn")), ("attn2", band_point(head, "attn2"))]

    fig = Figure(size = (720, 460))
    ax  = Axis(fig[1, 1];
               xlabel = "development stage", ylabel = "precision at recall floor 0.80",
               xticks = ([1, 2, 3], ["data\n(variety)", "capacity\n(width)", "aggregation\n(gem)"]))

    scatter_alts!(ax, 1, data_alts)
    scatter_alts!(ax, 2, cap_alts)
    scatter_alts!(ax, 3, agg_alts)

    xs  = [1.0, 2.0, 3.0]
    ms  = [p.mean for p in spine]
    los = [p.lo for p in spine]
    his = [p.hi for p in spine]
    lines!(ax, xs, ms; color = SPINE, linewidth = 1.5)
    errorbars!(ax, xs, ms, ms .- los, his .- ms; color = SPINE, linewidth = 1.2, whiskerwidth = 7)
    scatter!(ax, xs, ms; color = SPINE, markersize = 10)
    for (x, m) in zip(xs, ms)
        text!(ax, x + 0.08, m; text = string(round(m; digits = 3)),
              align = (:left, :center), fontsize = 9, color = SPINE)
    end

    allpts = vcat(spine, [p for (_, p) in vcat(data_alts, cap_alts, agg_alts)])
    xlims!(ax, 0.4, 3.5)
    ylims!(ax, minimum(p.lo for p in allpts) - 0.05, maximum(p.hi for p in allpts) + 0.03)

    elems = [
        [LineElement(color = SPINE, linewidth = 1.5),
         MarkerElement(color = SPINE, marker = :circle, markersize = 9)],
        MarkerElement(color = :white, marker = :circle, markersize = 8,
                      strokecolor = OTHER, strokewidth = 1.2),
    ]
    axislegend(ax, elems, ["promoted (carried forward)", "tried, not promoted"];
               position = :lt, framevisible = true, framewidth = 0.6, labelsize = 8.5,
               rowgap = 2, padding = (6, 6, 4, 4))

    mkpath(OUTDIR)
    pdf = joinpath(OUTDIR, "development_ladder.pdf")
    png = joinpath(OUTDIR, "development_ladder.png")
    save(pdf, fig; pt_per_unit = 1)
    save(png, fig; px_per_unit = 3)
    @assert isfile(pdf) && isfile(png) "outputs not written"
    println("wrote $pdf and $png")
end

main()
