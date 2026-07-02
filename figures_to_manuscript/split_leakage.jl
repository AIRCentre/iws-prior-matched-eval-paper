# Fig 2 — the leakage-controlled split, in two panels.
#
#   (a) the design: overlapping Wave-mode footprints at a recurrence site form one
#       hotspot (the leakage unit). Its passes are shared across train/dev/lockbox
#       (the interpolation split, reported here); whole hotspots can instead be held
#       out (the extrapolation split, a provision).
#   (b) the 6,868 confirmed positives on the globe, coloured by split — the
#       recurrence-site clustering the hotspot unit exists to guard against.
#
# Negatives are a count, not a geography, so they enter only as the prior annotation.
#
# usage: julia --project=. split_leakage.jl [--outdir DIR]

using CSV, DataFrames, JSON3
using CairoMakie, GeoMakie
CairoMakie.activate!()

const ASOF = "20260621T120557Z"

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, "experiments", "2026-06_prior-aware-retrain", "manifest",
                        "split_manifest_$(ASOF).csv")) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

function parse_outdir(args)
    i = findfirst(==("--outdir"), args)
    i !== nothing && i < length(args) ? args[i + 1] : @__DIR__
end

const REPO   = find_repo_root()
const ITER1  = joinpath(REPO, "experiments", "2026-06_prior-aware-retrain")
const OUTDIR = parse_outdir(ARGS)

# Okabe–Ito, the paper's qualitative standard (FIGURES.md). Lockbox gets vermillion so
# the sealed set stands out; the extrapolation holdout is grey (no split assigned).
const TRAIN   = RGBf(0.337, 0.706, 0.914)   # #56B4E9 sky blue
const DEV     = RGBf(0.902, 0.624, 0.000)   # #E69F00 orange
const LOCKBOX = RGBf(0.835, 0.369, 0.000)   # #D55E00 vermillion
const HELDOUT = RGBf(0.60, 0.60, 0.60)

split_colour(s) = s == "train" ? TRAIN : s == "dev" ? DEV : LOCKBOX

function load_positives()
    pos  = CSV.read(joinpath(ITER1, "results", "positives_hotspot_id_$(ASOF).csv"), DataFrame)
    man  = CSV.read(joinpath(ITER1, "manifest", "split_manifest_$(ASOF).csv"), DataFrame)
    posm = man[man.label .== 1, [:serial_id, :split]]
    j = leftjoin(pos, posm, on = :serial_id)
    @assert nrow(j) == 6868 "expected 6868 positives, got $(nrow(j))"
    @assert !any(ismissing, j.split) "some positives resolved no split"
    j
end

load_basis() = JSON3.read(read(joinpath(ITER1, "results", "split_sizing_basis_$(ASOF).json"), String))

commas(n) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => ",")

# ── panel (a): the design schematic (drawn, not data) ─────────────────────────
#
# A wide banner: hotspot A on the left (interpolation, passes coloured by split), a
# split key in the middle, hotspot B on the right (extrapolation, held out whole).

const FPW, FPH = 1.8, 0.7   # one acquisition footprint

function dashbox!(ax, x0, y0, x1, y1)
    pts = Point2f[(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    lines!(ax, pts; color = :black, linewidth = 1.2, linestyle = :dash)
end

# draw a stack of overlapping passes from a group origin, box them, return the box
function hotspot!(ax, ox, oy, passes; pad = 0.32)
    xs = Float64[]; ys = Float64[]
    for (dx, dy, c) in passes
        x, y = ox + dx, oy + dy
        poly!(ax, Rect2f(x, y, FPW, FPH); color = (c, 0.55), strokecolor = c, strokewidth = 1.1)
        push!(xs, x); push!(ys, y)
    end
    box = (minimum(xs) - pad, minimum(ys) - pad, maximum(xs) + FPW + pad, maximum(ys) + FPH + pad)
    dashbox!(ax, box...)
    box
end

function draw_schematic!(ax)
    hidedecorations!(ax); hidespines!(ax)
    xlims!(ax, 0, 16); ylims!(ax, 0.3, 3.6)

    # hotspot A — interpolation: passes distributed across the three sets
    a = hotspot!(ax, 1.4, 1.35, [(0.0, 0.0, TRAIN), (0.35, 0.28, TRAIN),
                                 (0.70, 0.10, DEV), (0.30, 0.50, LOCKBOX)])
    acx = (a[1] + a[3]) / 2
    text!(ax, acx, a[4] + 0.08; text = "hotspot = footprint overlap",
          align = (:center, :bottom), fontsize = 10)
    text!(ax, acx, a[2] - 0.1; text = "interpolation:\npasses split across train / dev / lockbox",
          align = (:center, :top), fontsize = 9)

    # split key, centred between the two hotspots
    for (i, (lab, c)) in enumerate([("train", TRAIN), ("dev", DEV), ("lockbox", LOCKBOX)])
        y = 2.3 - (i - 1) * 0.5
        poly!(ax, Rect2f(6.5, y, 0.42, 0.36); color = c)
        text!(ax, 7.05, y + 0.18; text = lab, align = (:left, :center), fontsize = 9)
    end

    # hotspot B — extrapolation: a whole unit held out
    b = hotspot!(ax, 10.6, 1.45, [(0.0, 0.0, HELDOUT), (0.40, 0.24, HELDOUT), (0.75, 0.06, HELDOUT)])
    bcx = (b[1] + b[3]) / 2
    text!(ax, bcx, b[2] - 0.1; text = "extrapolation:\nwhole hotspot held out (unseen site)",
          align = (:center, :top), fontsize = 9)
end

# ── panel (b): the positives on the globe, by split ───────────────────────────

function draw_map!(ga, j)
    lines!(ga, GeoMakie.coastlines(); color = (:gray30, 0.6), linewidth = 0.4)
    for s in ("train", "dev", "lockbox")
        sub = j[j.split .== s, :]
        scatter!(ga, Float64.(sub.centre_lon), Float64.(sub.centre_lat);
                 markersize = 3, color = (split_colour(s), 0.6))
    end
end

# horizontal legend below the map — in-axis placement collides with the point field
function split_legend!(pos, j)
    order = ("train", "dev", "lockbox")
    elems = [MarkerElement(color = split_colour(s), marker = :circle, markersize = 9) for s in order]
    lbls  = ["$s ($(commas(count(==(s), j.split))))" for s in order]
    Legend(pos, elems, lbls; orientation = :horizontal, framevisible = true,
           framewidth = 0.6, labelsize = 9, colgap = 18, patchsize = (12, 12),
           padding = (8, 8, 4, 4))
end

function main()
    set_theme!(Theme(fontsize = 10,
        Axis = (xlabelsize = 11, ylabelsize = 11, xticklabelsize = 9, yticklabelsize = 9,
                titlesize = 12, spinewidth = 0.8, xtickwidth = 0.6, ytickwidth = 0.6)))

    j     = load_positives()
    basis = load_basis()

    fig = Figure(size = (820, 720))

    axa = Axis(fig[1, 1]; aspect = DataAspect())
    draw_schematic!(axa)

    ga = GeoAxis(fig[2, 1]; dest = "+proj=natearth")
    draw_map!(ga, j)

    split_legend!(fig[3, 1], j)

    Label(fig[4, 1],
        "$(commas(basis.totals.pos)) confirmed positives shown; " *
        "$(commas(basis.totals.neg)) verified negatives held at the operational prior " *
        "(π = $(basis.prior)); pinned $(ASOF).";
        fontsize = 8.5, color = :gray25)

    Label(fig[1, 1, TopLeft()], "(a)"; fontsize = 13, font = :bold, padding = (0, 6, 6, 0))
    Label(fig[2, 1, TopLeft()], "(b)"; fontsize = 13, font = :bold, padding = (0, 6, 6, 0))

    # banner is short; lock the map row to the natural-earth aspect so no vertical
    # slack opens between (b) and the map, then trim the figure to the layout
    rowsize!(fig.layout, 1, Fixed(150))
    rowsize!(fig.layout, 2, Aspect(1, 0.5))
    resize_to_layout!(fig)

    mkpath(OUTDIR)
    pdf = joinpath(OUTDIR, "split_leakage.pdf")
    png = joinpath(OUTDIR, "split_leakage.png")
    save(pdf, fig; pt_per_unit = 1)
    save(png, fig; px_per_unit = 3)
    @assert isfile(pdf) && isfile(png) "outputs not written"
    println("wrote $pdf and $png")
end

main()
