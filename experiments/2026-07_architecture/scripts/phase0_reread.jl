# phase0_reread.jl — the Phase-0 set-level re-derivation (A2). Reads iteration-1's
# committed dev scores and per-run thresholds, rebuilds each run's false-positive and
# false-negative id-sets, and reads the attribution off the SETS rather than the
# aggregate contrasts: the irreducible cross-cell core, the variety-attributable
# difference, the ratio-pair monotone check, and seed-stability. Dev-only, no GPU.
#
# Integrity guard: the derived |FP|,|FN| are checked against metrics.csv's recorded
# counts. Scores live 6-dp on disk while the recorded counts came from full Float32, so
# a boundary scene can round across the threshold — a wobble of <= 2 is rounding, not a
# join error; anything larger is a real mismatch and aborts.

using CSV, DataFrames, CairoMakie, JSON3, Statistics
include(joinpath(@__DIR__, "phase0_sets.jl"))

const HERE   = @__DIR__
const ITER1  = normpath(joinpath(HERE, "..", "..", "2026-06_prior-aware-retrain", "results"))
const RUNS   = joinpath(ITER1, "runs")
const OUTDIR = normpath(joinpath(HERE, "..", "results"))
const FIGDIR = joinpath(OUTDIR, "figures")
const CELLS  = ["A", "C", "D", "E"]
const SEEDS  = [11, 23, 41, 59, 83]

fmt(v) = join((string(round(x, digits = 3)) for x in v), ", ")

function load_runs()
    metrics = CSV.read(joinpath(RUNS, "metrics.csv"), DataFrame)
    dev = metrics[metrics.split .== "dev", :]
    fp = Dict{Tuple{String,Int},Set{Int}}()
    fn = Dict{Tuple{String,Int},Set{Int}}()
    sdf = Dict{Tuple{String,Int},DataFrame}()
    integ = NamedTuple[]
    for c in CELLS, s in SEEDS
        row = dev[(dev.cell .== c) .& (dev.seed .== s), :]
        nrow(row) == 1 || error("metrics.csv: expected one dev row for $c seed $s, got $(nrow(row))")
        t = row.threshold[1]
        df = CSV.read(joinpath(RUNS, "$(c)_seed$(s)", "scores_dev.csv"), DataFrame)
        es = error_sets(df.serial_id, df.score, df.label, t)
        fp[(c, s)] = es.fp; fn[(c, s)] = es.fn; sdf[(c, s)] = df
        push!(integ, (cell = c, seed = s, dfp = es.n_fp - row.fp[1], dfn = es.n_fn - row.fn[1]))
    end
    pin = unique(dev.manifest_pin); sha = unique(dev.harness_sha)
    length(pin) == 1 || error("mixed manifest pins in metrics.csv: $pin")
    length(sha) == 1 || error("mixed harness shas in metrics.csv: $sha")
    return dev, fp, fn, sdf, integ, pin[1], sha[1]
end

# median score shift b - a on the shared dev scenes of a ratio pair, by class
function score_shift(sdf, a, b, s)
    j = innerjoin(sdf[(a, s)], sdf[(b, s)], on = :serial_id, makeunique = true)
    pos = j[j.label .== 1, :]; neg = j[j.label .== 0, :]
    return (pos = median(pos.score_1 .- pos.score), neg = median(neg.score_1 .- neg.score))
end

function main()
    mkpath(FIGDIR)
    dev, fp, fn, sdf, integ, pin, sha = load_runs()

    max_fp_wobble = maximum(abs(r.dfp) for r in integ)
    max_fn_wobble = maximum(abs(r.dfn) for r in integ)
    exact = count(r -> r.dfp == 0 && r.dfn == 0, integ)
    @assert max_fp_wobble <= 2 && max_fn_wobble <= 2 "confusion reproduction off by > 2 — not rounding"

    mean_fp = Dict(c => mean(length(fp[(c, s)]) for s in SEEDS) for c in CELLS)

    hard_core = core([fp[(c, s)] for c in CELLS for s in SEEDS])       # wrong everywhere, every seed
    perseed_core = Dict(s => core([fp[(c, s)] for c in CELLS]) for s in SEEDS)
    mean_perseed_core = mean(length(perseed_core[s]) for s in SEEDS)

    var_bal = [length(fixed_by(fp[("A", s)], [fp[("D", s)]])) for s in SEEDS]  # A∖D (variety fixed, balanced)
    var_op  = [length(fixed_by(fp[("E", s)], [fp[("C", s)]])) for s in SEEDS]  # E∖C (variety fixed, operational)
    rev_bal = [length(fixed_by(fp[("D", s)], [fp[("A", s)]])) for s in SEEDS]  # D∖A (wide newly wrong)
    rev_op  = [length(fixed_by(fp[("C", s)], [fp[("E", s)]])) for s in SEEDS]  # C∖E

    j_AE = [jaccard(fp[("A", s)], fp[("E", s)]) for s in SEEDS]
    j_DC = [jaccard(fp[("D", s)], fp[("C", s)]) for s in SEEDS]
    sh_AE = [score_shift(sdf, "A", "E", s) for s in SEEDS]
    sh_DC = [score_shift(sdf, "D", "C", s) for s in SEEDS]

    stab = Dict(c => mean_pairwise_jaccard([fp[(c, s)] for s in SEEDS]) for c in CELLS)

    # ---- figures ----
    let
        fig = Figure(size = (560, 360))
        ax = Axis(fig[1, 1], xticks = (1:4, CELLS), ylabel = "mean |FP| over seeds",
                  title = "Dev false positives at recall 0.80")
        barplot!(ax, 1:4, [mean_fp[c] for c in CELLS], color = :steelblue)
        hlines!(ax, [length(hard_core)], color = :firebrick, linestyle = :dash,
                label = "core (all cells, all seeds) = $(length(hard_core))")
        axislegend(ax; position = :rt)
        save(joinpath(FIGDIR, "phase0_fp_core.pdf"), fig)
        save(joinpath(FIGDIR, "phase0_fp_core.png"), fig)
    end
    let s = 11
        j = innerjoin(sdf[("A", s)], sdf[("E", s)], on = :serial_id, makeunique = true)
        fig = Figure(size = (440, 440))
        ax = Axis(fig[1, 1], xlabel = "score A (balanced)", ylabel = "score E (operational)",
                  title = "Ratio pair A vs E, seed $s")
        scatter!(ax, j.score, j.score_1; color = (:steelblue, 0.25), markersize = 3)
        ablines!(ax, 0.0, 1.0; color = :black, linestyle = :dash)
        save(joinpath(FIGDIR, "phase0_ratio_shift_AE.pdf"), fig)
        save(joinpath(FIGDIR, "phase0_ratio_shift_AE.png"), fig)
    end
    let
        fig = Figure(size = (560, 360))
        ax = Axis(fig[1, 1], xticks = (1:4, CELLS), ylabel = "mean pairwise Jaccard (FP sets)",
                  title = "Seed-stability of the FP set")
        barplot!(ax, 1:4, [stab[c] for c in CELLS], color = :seagreen)
        ylims!(ax, 0, 1)
        save(joinpath(FIGDIR, "phase0_seed_stability.pdf"), fig)
        save(joinpath(FIGDIR, "phase0_seed_stability.png"), fig)
    end

    # ---- summary (json + md) ----
    summary = (
        provenance = (source = "iteration-1 results/runs", manifest_pin = pin, harness_sha = sha),
        integrity = (exact_runs = exact, of = length(integ),
                     max_fp_wobble = max_fp_wobble, max_fn_wobble = max_fn_wobble),
        mean_fp = mean_fp,
        core = (hard_all_cells_all_seeds = length(hard_core), mean_perseed = mean_perseed_core),
        variety_fixed = (A_minus_D = var_bal, E_minus_C = var_op,
                         rev_D_minus_A = rev_bal, rev_C_minus_E = rev_op),
        ratio_fp_jaccard = (AE = j_AE, DC = j_DC),
        ratio_score_shift_median = (AE = sh_AE, DC = sh_DC),
        seed_stability = stab,
    )
    open(joinpath(OUTDIR, "phase0_summary.json"), "w") do io
        JSON3.pretty(io, summary)
    end

    open(joinpath(OUTDIR, "phase0_summary.md"), "w") do io
        println(io, "# Phase 0 — set-level re-derivation (A2)\n")
        println(io, "Source iteration-1 `results/runs` · manifest pin `$pin` · harness `$sha` · ",
                    "dev split, recall 0.80, each run's own recorded threshold.\n")
        println(io, "Integrity: $exact/$(length(integ)) runs reproduce metrics.csv confusion exactly; ",
                    "max |FP| wobble $max_fp_wobble, max |FN| wobble $max_fn_wobble (6-dp rounding).\n")
        println(io, "## Irreducible core\n")
        println(io, "- FP wrong in every cell at every seed: **$(length(hard_core))**")
        println(io, "- Mean per-seed 4-cell core: $(round(mean_perseed_core, digits = 1))")
        println(io, "- Mean |FP| per cell: ", join(["$c $(round(mean_fp[c], digits = 1))" for c in CELLS], ", "), "\n")
        println(io, "## Variety-attributable FP (seed-paired)\n")
        println(io, "- A∖D (balanced, variety fixes): [$(fmt(var_bal))]; reverse D∖A: [$(fmt(rev_bal))]")
        println(io, "- E∖C (operational, variety fixes): [$(fmt(var_op))]; reverse C∖E: [$(fmt(rev_op))]\n")
        println(io, "## Ratio-pair monotone check (seed-paired)\n")
        println(io, "- FP Jaccard A vs E: [$(fmt(j_AE))]; D vs C: [$(fmt(j_DC))]")
        println(io, "- Median score shift E-A (pos / neg): ",
                    join(["$(round(x.pos, digits=3))/$(round(x.neg, digits=3))" for x in sh_AE], ", "))
        println(io, "- Median score shift C-D (pos / neg): ",
                    join(["$(round(x.pos, digits=3))/$(round(x.neg, digits=3))" for x in sh_DC], ", "), "\n")
        println(io, "## Seed-stability (mean pairwise Jaccard of FP sets)\n")
        println(io, "- ", join(["$c $(round(stab[c], digits = 3))" for c in CELLS], ", "))
    end

    println("integrity: $exact/$(length(integ)) exact, max wobble fp=$max_fp_wobble fn=$max_fn_wobble")
    println("hard core (all cells, all seeds): ", length(hard_core))
    println("mean per-seed core: ", round(mean_perseed_core, digits = 1))
    println("mean |FP| per cell: ", [(c, round(mean_fp[c], digits = 1)) for c in CELLS])
    println("variety A∖D: ", var_bal, "  E∖C: ", var_op)
    println("ratio FP jaccard AE: ", round.(j_AE, digits = 3), "  DC: ", round.(j_DC, digits = 3))
    println("seed-stability: ", [(c, round(stab[c], digits = 3)) for c in CELLS])
    println("wrote phase0_summary.{md,json} and figures/phase0_*")
end

main()
