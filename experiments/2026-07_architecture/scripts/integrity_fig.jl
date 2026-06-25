# integrity_fig.jl — the near-duplicate distribution figure for the integrity note.
# Reads sim_sample.jl's results and shows (left) the structural-similarity distribution
# of same-site cross-split pairs against the different-site control, and (right) how that
# similarity behaves with time-gap — the two together say "exposure high, similarity at
# the null, no short-gap spike". Analysis env (CairoMakie).

using CairoMakie, Statistics

const RES = ARGS[1]
const OUTDIR = ARGS[2]

function load(path)
    g = String[]; gap = Int[]; c = Float64[]
    open(path) do io
        readline(io)
        for l in eachline(io)
            isempty(strip(l)) && continue
            f = split(strip(l), ',')
            push!(g, f[1]); push!(gap, parse(Int, f[2])); push!(c, parse(Float64, f[3]))
        end
    end
    return g, gap, c
end

vals(g, c, grp) = [c[i] for i in eachindex(g) if g[i] == grp && !isnan(c[i])]

function main()
    mkpath(OUTDIR)
    g, gap, c = load(RES)
    groups = ("control", "dev_train", "lockbox_train")
    labels = Dict("control" => "different-site (null)",
                  "dev_train" => "dev–train, same site",
                  "lockbox_train" => "lockbox–train, same site")
    cols = Dict("control" => (:grey, 0.55), "dev_train" => (:steelblue, 0.55),
                "lockbox_train" => (:firebrick, 0.45))

    fig = Figure(size = (960, 380))

    ax1 = Axis(fig[1, 1], xlabel = "structural similarity (Pearson, 32×32 fingerprint)",
               ylabel = "density", title = "Same-site cross-split pairs sit at the null")
    bins = range(-0.4, 0.8, length = 25)
    for grp in groups
        hist!(ax1, vals(g, c, grp); bins = bins, normalization = :pdf,
              color = cols[grp], label = labels[grp])
    end
    vlines!(ax1, [0.8], color = :black, linestyle = :dash)
    text!(ax1, 0.8, 0; text = "  near-dup\n  threshold", align = (:left, :bottom), fontsize = 10)
    axislegend(ax1; position = :rt, framevisible = false)

    ax2 = Axis(fig[1, 2], xlabel = "time-gap between the two acquisitions",
               ylabel = "median similarity", title = "No short-gap spike",
               xticks = (1:4, ["≤16 d", "17–90", "91–365", ">365"]))
    binsdef = ((0, 16), (17, 90), (91, 365), (366, 10^6))
    for (grp, col) in (("dev_train", :steelblue), ("lockbox_train", :firebrick))
        ys = Float64[]
        for (lo, hi) in binsdef
            v = [c[i] for i in eachindex(g) if g[i] == grp && !isnan(c[i]) && lo <= gap[i] <= hi]
            push!(ys, isempty(v) ? NaN : median(v))
        end
        scatterlines!(ax2, 1:4, ys; color = col, label = labels[grp])
    end
    ctrl = median(vals(g, c, "control"))
    hlines!(ax2, [ctrl], color = :grey, linestyle = :dash, label = "control median")
    ylims!(ax2, -0.05, 0.85)
    axislegend(ax2; position = :rt, framevisible = false)

    save(joinpath(OUTDIR, "integrity_similarity.png"), fig)
    save(joinpath(OUTDIR, "integrity_similarity.pdf"), fig)
    println("wrote integrity_similarity.{png,pdf} to ", OUTDIR)
end

main()
