#!/usr/bin/env julia
# summarise_runs.jl — S9 attribution for the iteration-1 factorial (iws-1).
#
# Reads the frozen results/runs/metrics.csv (the twenty S7 dev runs) and produces, all on
# dev at the operational prior with recall pinned at or above 0.80: per-cell means with
# 95% t-CIs (op precision@r0.80, AUC, op recall, op F1, AP); the seed-paired contrasts —
# variety (D-A, C-E), ratio (E-A, C-D), combined (C-A) and the variety x ratio interaction
# (A-D-E+C), each a one-sample t over the five per-seed differences (n=5, df=4), on op
# precision and on AUC (the prior-free ranking metric, the H2 fingerprint of D03); and the
# partial D07 reporting axis — balanced-test against operational-prior-test, per cell.
#
# The D07 third column (real operational) is a post-deployment measurement and the old-model
# row is blocked on iws-10 (its balanced number presently comes from the GMD draft, a
# different network, D25), so both are left as gaps rather than filled with a stand-in.
#
# Cells and seeds come from config/arms.jl, never restated here. Provenance — harness_sha
# and manifest_pin — is read from metrics.csv and asserted constant across the twenty rows.
# Deterministic and CPU-only; the seed pairing removes the per-seed data draw, so the
# contrast CIs are within-cell run variance. Outputs land in results/ and results/figures/.
#
#   julia --project=<analysis> summarise_runs.jl [--metrics CSV] [--outdir DIR]

using CSV, DataFrames, Statistics, HypothesisTests, Printf, Dates
using CairoMakie

const HERE = @__DIR__
const EXP  = normpath(joinpath(HERE, ".."))

include(joinpath(EXP, "config", "controls.jl"))   # CONTROLS
include(joinpath(EXP, "config", "arms.jl"))        # SEEDS, ARMS

# Cells in arms.jl order (A, C, D, E); matched as strings against the metrics.csv column.
const CELLS = collect(keys(ARMS))

# Each contrast is a per-seed linear combination of cells. Because the pairing is by seed
# every term shares the same StableRNG data draw, so the difference isolates run variance.
const CONTRASTS = (
    (name = "variety D-A (balanced)",    coeffs = (:D => 1, :A => -1)),
    (name = "variety C-E (operational)", coeffs = (:C => 1, :E => -1)),
    (name = "ratio E-A (narrow)",        coeffs = (:E => 1, :A => -1)),
    (name = "ratio C-D (wide)",          coeffs = (:C => 1, :D => -1)),
    (name = "combined C-A",              coeffs = (:C => 1, :A => -1)),
    (name = "interaction A-D-E+C",       coeffs = (:A => 1, :C => 1, :D => -1, :E => -1)),
)

const CONTRAST_METRICS = (:op_precision, :auc)
const CELL_METRICS     = (:op_precision, :auc, :op_recall, :op_f1, :ap)

function parse_args(args)
    metrics = joinpath(EXP, "results", "runs", "metrics.csv")
    outdir  = joinpath(EXP, "results")
    i = 1
    while i <= length(args)
        a = args[i]
        if     a == "--metrics"; metrics = args[i + 1]; i += 2
        elseif a == "--outdir";  outdir  = args[i + 1]; i += 2
        else error("unknown argument: $a")
        end
    end
    return metrics, outdir
end

read_metrics(path) = CSV.read(path, DataFrame;
    types = Dict(:cell => String, :harness_sha => String, :manifest_pin => String))

# Everything downstream leans on these, so check once up front (technical rule 8).
function preflight(df)
    want_cells = sort(String.(CELLS))
    want_seeds = sort(collect(SEEDS))
    @assert nrow(df) == length(CELLS) * length(SEEDS) "expected $(length(CELLS) * length(SEEDS)) rows, got $(nrow(df))"
    @assert all(df.split .== "dev") "S9 reads dev only; found a non-dev row"
    @assert sort(unique(df.cell)) == want_cells "cells $(sort(unique(df.cell))) != $want_cells"
    @assert sort(unique(df.seed)) == want_seeds "seeds $(sort(unique(df.seed))) != $want_seeds"
    @assert length(unique(zip(df.cell, df.seed))) == nrow(df) "duplicate (cell, seed) rows"
    @assert length(unique(df.harness_sha)) == 1 "harness_sha is not constant across runs"
    @assert length(unique(df.manifest_pin)) == 1 "manifest_pin is not constant across runs"
    @assert all(df.n_pos .== 865) "dev positive count != 865 in some row"
    @assert all(df.n_neg .== 16435) "dev negative count != 16435 in some row"
    @assert all(df.op_recall .>= 0.80 - 1e-9) "a run's operating point fell below the 0.80 recall floor"
    return (harness_sha = first(df.harness_sha), manifest_pin = first(df.manifest_pin))
end

# (cell, seed) -> its run row. Errors on a missing pair or a duplicate.
function build_lookup(df)
    lk = Dict{Tuple{String,Int}, DataFrameRow}()
    for r in eachrow(df)
        key = (r.cell, r.seed)
        haskey(lk, key) && error("duplicate row for $key")
        lk[key] = r
    end
    for c in CELLS, s in SEEDS
        haskey(lk, (String(c), s)) || error("missing run for $(c) seed $(s)")
    end
    return lk
end

# The five per-seed values of a cell combination, in SEEDS order.
seed_combo(lk, coeffs, col) =
    [sum(k * lk[(String(cell), s)][col] for (cell, k) in coeffs) for s in SEEDS]

# Point estimate and 95% interval for a paired vector: mean/se from Statistics, the
# interval from the one-sample t so the small-n quantile is the right one.
function tstat(vals)
    v  = collect(float.(vals))
    tt = OneSampleTTest(v)
    lo, hi = confint(tt)
    return (mean = mean(v), se = std(v) / sqrt(length(v)),
            lo = lo, hi = hi, p = pvalue(tt), n = length(v))
end

function cell_table(lk)
    rows = NamedTuple[]
    raw  = Dict{Symbol, Dict{Symbol, Vector{Float64}}}()
    for c in CELLS
        raw[c] = Dict{Symbol, Vector{Float64}}()
        for col in CELL_METRICS
            vals = [Float64(lk[(String(c), s)][col]) for s in SEEDS]
            raw[c][col] = vals
            st = tstat(vals)
            push!(rows, (cell = String(c), metric = String(col),
                         mean = st.mean, lo = st.lo, hi = st.hi))
        end
    end
    return DataFrame(rows), raw
end

function contrast_table(lk)
    rows = NamedTuple[]
    for ct in CONTRASTS, col in CONTRAST_METRICS
        st = tstat(seed_combo(lk, ct.coeffs, col))
        push!(rows, (contrast = ct.name, metric = String(col),
                     mean = st.mean, se = st.se, lo = st.lo, hi = st.hi,
                     t = st.mean / st.se, p = st.p, n = st.n))
    end
    return DataFrame(rows)
end

function d07_table(lk)
    rows = NamedTuple[]
    cols = (("balanced",    :bal_precision, :bal_recall, :bal_f1),
            ("operational", :op_precision,  :op_recall,  :op_f1))
    for c in CELLS, (scoring, pc, rc, fc) in cols
        pm = tstat([Float64(lk[(String(c), s)][pc]) for s in SEEDS])
        rm = tstat([Float64(lk[(String(c), s)][rc]) for s in SEEDS])
        fm = tstat([Float64(lk[(String(c), s)][fc]) for s in SEEDS])
        push!(rows, (cell = String(c), scoring = scoring,
                     precision = pm.mean, precision_lo = pm.lo, precision_hi = pm.hi,
                     recall = rm.mean, recall_lo = rm.lo, recall_hi = rm.hi,
                     f1 = fm.mean, f1_lo = fm.lo, f1_hi = fm.hi))
    end
    return DataFrame(rows)
end

# Variety on the x-axis (narrow/wide), one line per ratio. The two lines rising left to
# right is the variety effect; the gap between them is the ratio effect; parallel lines
# mean no interaction. Faint points are the five seeds behind each cell mean.
function make_figure(cellraw, path_base)
    xof = Dict(:A => 1, :E => 1, :D => 2, :C => 2)
    series = (((:A, :D), "balanced 1:1",        -0.04),
              ((:E, :C), "operational ~1:18",    0.04))
    fig = Figure(size = (940, 430))
    panels = ((:op_precision, "precision @ recall 0.80", "operating-point precision"),
              (:auc,          "ROC-AUC",                  "ranking"))
    for (j, (col, ylab, title)) in enumerate(panels)
        ax = Axis(fig[1, j]; xticks = ([1, 2], ["narrow", "wide"]),
                  xlabel = "negative variety", ylabel = ylab, title = title)
        xlims!(ax, 0.6, 2.4)
        for (cells, label, off) in series
            xs = [xof[c] + off for c in cells]
            ms = [mean(cellraw[c][col]) for c in cells]
            hs = [confint(OneSampleTTest(cellraw[c][col]))[2] - mean(cellraw[c][col]) for c in cells]
            for c in cells
                scatter!(ax, fill(xof[c] + off, length(SEEDS)), cellraw[c][col];
                         color = (:gray, 0.35), markersize = 5)
            end
            lines!(ax, xs, ms; label = label)
            errorbars!(ax, xs, ms, hs; whiskerwidth = 8)
            scatter!(ax, xs, ms; markersize = 11)
        end
        j == 1 && axislegend(ax; position = :lt)
    end
    save(path_base * ".pdf", fig)
    save(path_base * ".png", fig; px_per_unit = 2)
    return nothing
end

function write_summary(path, cells_df, contr_df, d07_df, prov, metrics_path)
    cellrow(c, metric) = first(filter(r -> r.cell == String(c) && r.metric == metric, eachrow(cells_df)))
    controw(name, metric) = only(filter(r -> r.contrast == name && r.metric == metric, eachrow(contr_df)))
    cm   = filter(:metric => ==("op_precision"), cells_df)
    best = cm[argmax(cm.mean), :]
    da   = controw("variety D-A (balanced)", "op_precision")
    ca   = controw("combined C-A", "op_precision")

    open(path, "w") do io
        println(io, "# Factorial attribution (S9)\n")
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) · ",
                "metrics `$(basename(metrics_path))` · harness `$(prov.harness_sha)` · ",
                "manifest pin `$(prov.manifest_pin)`. Dev split, operational prior, recall ≥ 0.80. ",
                "$(length(SEEDS)) seeds per cell; CIs are 95% one-sample t (df $(length(SEEDS) - 1)) on the ",
                "seed-paired values.\n")

        println(io, "## Per-cell means (95% CI)\n")
        println(io, "| cell | variety | ratio | op P\\@0.80 | AUC | op recall | op F1 | AP |")
        println(io, "|---|---|---|---|---|---|---|---|")
        for c in CELLS
            p = cellrow(c, "op_precision"); a = cellrow(c, "auc")
            rc = cellrow(c, "op_recall"); f = cellrow(c, "op_f1"); ap = cellrow(c, "ap")
            @printf(io, "| %s | %s | %s | %.4f [%.4f, %.4f] | %.4f | %.4f | %.4f | %.4f |\n",
                    String(c), String(ARMS[c].variety), String(ARMS[c].ratio),
                    p.mean, p.lo, p.hi, a.mean, rc.mean, f.mean, ap.mean)
        end

        println(io, "\n## Seed-paired contrasts\n")
        println(io, "| contrast | metric | mean | 95% CI | t | p |")
        println(io, "|---|---|---|---|---|---|")
        for r in eachrow(contr_df)
            @printf(io, "| %s | %s | %+.4f | [%+.4f, %+.4f] | %+.2f | %.3f |\n",
                    r.contrast, r.metric, r.mean, r.lo, r.hi, r.t, r.p)
        end

        println(io, "\n## D07 reporting axis (partial)\n")
        println(io, "Balanced-test against operational-prior-test, per cell. The real-operational ",
                "column is a post-deployment measurement (pending) and the old-model row is blocked on ",
                "iws-10 — its balanced figure currently comes from the GMD draft, a different network ",
                "(D25) — so neither is filled here.\n")
        println(io, "| cell | scoring | precision | recall | F1 |")
        println(io, "|---|---|---|---|---|")
        for r in eachrow(d07_df)
            @printf(io, "| %s | %s | %.4f [%.4f, %.4f] | %.4f | %.4f |\n",
                    r.cell, r.scoring, r.precision, r.precision_lo, r.precision_hi, r.recall, r.f1)
        end

        println(io, "\n## Read\n")
        @printf(io, "Best cell on op precision\\@r0.80 is **%s** (%.4f). Variety D-A is %+.4f, ",
                best.cell, best.mean, da.mean)
        @printf(io, "CI [%+.4f, %+.4f] — %s. ", da.lo, da.hi,
                da.lo > 0 ? "clears zero, variety helps" : "includes zero")
        @printf(io, "Combined C-A is %+.4f, CI [%+.4f, %+.4f] — %s.\n", ca.mean, ca.lo, ca.hi,
                ca.lo > 0 ? "clears zero" : "includes zero")
        println(io, "\nArm B (S8) is the remaining cross-check on the prior effect. Calibration is a ",
                "monotone transform of the score, so it cannot move precision at a recall-pinned ",
                "operating point: it ties Arm A on this metric by construction, and the decision rule's ",
                "\"beats Arm B\" clause therefore reduces to \"beats Arm A\". The lockbox stays sealed ",
                "(S10). The branch decision and its reasoning belong in FINDINGS.md.")
    end
    return nothing
end

function main()
    metrics_path, outdir = parse_args(ARGS)
    df   = read_metrics(metrics_path)
    prov = preflight(df)
    lk   = build_lookup(df)

    cells_df, raw = cell_table(lk)
    contr_df = contrast_table(lk)
    d07_df   = d07_table(lk)

    mkpath(outdir)
    figdir = joinpath(outdir, "figures"); mkpath(figdir)
    CSV.write(joinpath(outdir, "factorial_cellmeans.csv"), cells_df)
    CSV.write(joinpath(outdir, "factorial_contrasts.csv"), contr_df)
    CSV.write(joinpath(outdir, "factorial_d07.csv"), d07_df)
    fig_base = joinpath(figdir, "factorial_interaction")
    make_figure(raw, fig_base)
    summary_path = joinpath(outdir, "factorial_summary.md")
    write_summary(summary_path, cells_df, contr_df, d07_df, prov, metrics_path)

    cm   = filter(:metric => ==("op_precision"), cells_df)
    best = cm[argmax(cm.mean), :]
    println("\nop_precision contrasts (mean [95% CI] p):")
    for r in eachrow(filter(:metric => ==("op_precision"), contr_df))
        @printf("  %-26s %+.4f [%+.4f, %+.4f]  p=%.3f\n", r.contrast, r.mean, r.lo, r.hi, r.p)
    end
    @printf("\nbest cell on op P@r0.80: %s (%.4f)\n", best.cell, best.mean)
    println("wrote:")
    for f in (summary_path,
              joinpath(outdir, "factorial_cellmeans.csv"),
              joinpath(outdir, "factorial_contrasts.csv"),
              joinpath(outdir, "factorial_d07.csv"),
              fig_base * ".pdf", fig_base * ".png")
        println("  ", f)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
