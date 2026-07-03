# Fig 3 — the cross-model false-negative core, migrated to figures_to_manuscript/.
#
# Plot-only: reads the frozen fn_core.json (the aggregation experiment's committed
# output, iws-13 step 4) and re-renders to the paper-2 figure style. The computation —
# the cross-seed, cross-architecture and cross-recipe intersections that define the core —
# stays in experiments/2026-07_aggregation/scripts/fn_core.jl; nothing is recomputed here.
#
# Two panels: (a) how many of gem's five seeds miss each dev positive, with the
# gem-persistent (5/5) and all-axes-core counts called out; (b) the step-6 band —
# forgone positives at each recall operating point, the systematic core drawn inside the
# forgone bar so the stochastic (recoverable) remainder reads off directly.
#
# usage: julia --project=. fn_core.jl [--outdir DIR]

using JSON3
using CairoMakie
CairoMakie.activate!()

const REL = joinpath("experiments", "2026-07_aggregation", "results", "fn_core.json")

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, REL)) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

function parse_outdir(args)
    i = findfirst(==("--outdir"), args)
    i !== nothing && i < length(args) ? args[i + 1] : @__DIR__
end

const SRC    = joinpath(find_repo_root(), REL)
const OUTDIR = parse_outdir(ARGS)

# ColorBrewer RdBu endpoints (FIGURES.md) for the two-ended systematic/stochastic split;
# the panel-(a) histogram is a single series, so it takes the blue endpoint to match.
const BLUE = RGBf(0.129, 0.400, 0.674)   # #2166ac
const RED  = RGBf(0.839, 0.376, 0.302)   # #d6604d

function main()
    set_theme!(Theme(fontsize = 10,
        Axis = (xlabelsize = 11, ylabelsize = 11, xticklabelsize = 9, yticklabelsize = 9,
                titlesize = 12, spinewidth = 0.8, xtickwidth = 0.6, ytickwidth = 0.6)))

    d = JSON3.read(read(SRC, String))

    mh    = d.gem_miss_hist
    ghist = [mh.missed_in_0, mh.missed_in_1, mh.missed_in_2, mh.missed_in_3, mh.missed_in_4, mh.missed_in_5]
    ncore = d.fn_core.n
    ngem  = d.gem_persistent.n
    band  = d.band_deploy_seed

    fig = Figure(size = (760, 340))

    # (a) cross-seed miss persistence — most positives are missed by no seed; a persistent
    # tail is missed by all five. Linear axis: the 0-seed mass and the 5/5 tail are the read.
    ax1 = Axis(fig[1, 1]; xlabel = "gem seeds missing the positive", ylabel = "positives",
               title = "Cross-seed miss persistence (gem)", xticks = 0:5)
    barplot!(ax1, 0:5, ghist; color = BLUE)
    text!(ax1, 5, Float64(ghist[6]); align = (:center, :bottom), offset = (0, 10),
          color = :gray30, fontsize = 9, text = "gem 5/5: $(ngem)\nall-axes core: $(ncore)")

    # (b) forgone recall at each band operating point, systematic core inside the forgone
    # bar — the uncovered blue is the stochastic (recoverable) remainder.
    xs   = 1:length(band)
    forg = [r.forgone for r in band]
    sysc = [r.systematic_core for r in band]
    ax2 = Axis(fig[1, 2]; xlabel = "recall operating point", ylabel = "forgone positives",
               title = "Forgone recall: systematic vs stochastic",
               xticks = (collect(xs), [string(r.recall) for r in band]))
    barplot!(ax2, xs, forg; color = BLUE, label = "stochastic (recoverable)")
    barplot!(ax2, xs, sysc; color = RED, label = "systematic (FN core)")
    axislegend(ax2; position = :rt, framevisible = true, framewidth = 0.6, labelsize = 8.5,
               padding = (6, 6, 4, 4), rowgap = 2)

    resize_to_layout!(fig)

    mkpath(OUTDIR)
    pdf = joinpath(OUTDIR, "fn_core.pdf")
    png = joinpath(OUTDIR, "fn_core.png")
    save(pdf, fig; pt_per_unit = 1)
    save(png, fig; px_per_unit = 3)
    @assert isfile(pdf) && isfile(png) "outputs not written"
    println("source: ", SRC)
    println("wrote $pdf and $png")
end

main()
