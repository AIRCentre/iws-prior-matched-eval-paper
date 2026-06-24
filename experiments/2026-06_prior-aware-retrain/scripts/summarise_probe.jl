#!/usr/bin/env julia
# summarise_probe.jl — read the convergence-probe dev curve and apply the D29 plateau
# rule to recommend CONTROLS.total_steps. Per cell, S is the earliest eval step from
# which a trailing-mean-smoothed (window 3) dev AUC stays within `tol` (0.01) of that
# cell's smoothed maximum for `hold` (3) consecutive evals — the knee, read through the
# constant-LR eval noise rather than off raw single-eval spikes. total_steps =
# (max-over-cells S) + one wide-pool epoch of margin, never below the one-epoch traversal
# floor; the epoch is derived from CONTROLS.batch_size and the manifest's train-negative
# count, not hard-coded (D27/D28/D29).
# Prints a per-cell table and the recommendation, and writes probe_summary.md beside the
# curve. Reads only the curve CSV (hand-parsed, no CSV dep) plus the manifest. CPU, no GPU.
#
#   julia --project=<harness> summarise_probe.jl [--curve CSV] [--manifest CSV] [--out MD]

using Printf, Dates

const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", "..", ".."))
const EXP  = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")

include(joinpath(ROOT, "src", "data.jl"))            # load_manifest, assert_manifest, ManifestRow
include(joinpath(EXP, "config", "controls.jl"))       # CONTROLS (batch_size)

# Plateau onset on a trailing-mean-smoothed curve. Single-eval dev-AUC spikes under the
# held constant LR run ~2-3x the old 0.005 tol (the dev set is small), so the raw curve
# both inflates the max with a noise spike and trips a hold-to-the-end test on any low
# final jitter. Smoothing with a short trailing window and requiring the within-tol band to
# hold for `hold` consecutive evals (not to the very end) reads the knee, not the noise;
# the production runs use cosine, which anneals past the late wandering this would otherwise
# mistake for non-convergence. sustained=false means no such run exists — the budget is too
# short (D29).
function plateau_onset(steps::Vector{Int}, aucs::Vector{Float64};
                       tol::Float64 = 0.01, window::Int = 3, hold::Int = 3)
    n = length(aucs)
    @assert n == length(steps) && n >= 1
    sm = similar(aucs)
    for i in 1:n
        lo = max(1, i - window + 1)
        sm[i] = sum(@view aucs[lo:i]) / (i - lo + 1)
    end
    m    = maximum(sm)
    band = m - tol
    inband(i) = sm[i] >= band
    for i in 1:(n - hold + 1)
        all(inband, i:(i + hold - 1)) &&
            return (S = steps[i], max_auc = m, auc_at_S = sm[i], sustained = true)
    end
    last_in = 0
    for i in 1:n
        inband(i) && (last_in = i)
    end
    j = last_in == 0 ? n : last_in
    return (S = steps[j], max_auc = m, auc_at_S = sm[j], sustained = false)
end

# total_steps from the slowest cell's onset plus one wide-pool epoch of margin, floored at
# one epoch (the wide cells must traverse their negative pool at least once). The epoch is
# the negative-pool size over the per-batch negative count — both from source.
function recommend_budget(S_max::Int, train_neg::Int, batch_size::Int)
    n_neg_per_batch = batch_size ÷ 2
    epoch = cld(train_neg, n_neg_per_batch)
    total = max(S_max + epoch, epoch)
    return (epoch = epoch, total = total, floor_binds = S_max + epoch <= epoch)
end

const CURVE_HEADER = ("cell", "step", "dev_auc", "dev_ap",
                      "dev_prec_at_080", "dev_recall_at_080", "dev_bce")

function parse_curve(path::AbstractString)
    rows = NamedTuple[]
    open(path) do io
        header = Tuple(split(strip(readline(io)), ','))
        header == CURVE_HEADER ||
            error("curve header $header does not match $CURVE_HEADER")
        for line in eachline(io)
            isempty(strip(line)) && continue
            f = split(line, ',')
            push!(rows, (cell = Symbol(f[1]), step = parse(Int, f[2]),
                         auc = parse(Float64, f[3]), ap = parse(Float64, f[4]),
                         prec = parse(Float64, f[5]), rec = parse(Float64, f[6]),
                         bce = parse(Float64, f[7])))
        end
    end
    isempty(rows) && error("no data rows in $path")
    return rows
end

function parse_args(args)
    curve    = joinpath(EXP, "results", "probe_curve_b32.csv")
    manifest = joinpath(EXP, "manifest", "split_manifest_20260621T120557Z.csv")
    out      = ""
    i = 1
    while i <= length(args)
        a = args[i]
        if     a == "--curve";    curve = args[i + 1];    i += 2
        elseif a == "--manifest"; manifest = args[i + 1]; i += 2
        elseif a == "--out";      out = args[i + 1];      i += 2
        else error("unknown argument: $a")
        end
    end
    isempty(out) && (out = joinpath(dirname(curve),
        "probe_summary_$(Dates.format(now(UTC), dateformat"yyyymmddTHHMMSSZ")).md"))
    return curve, manifest, out
end

# Per-cell rollup in first-seen cell order, each cell's rows sorted by step.
function summarise(rows)
    cells = unique(r.cell for r in rows)
    out = NamedTuple[]
    for c in cells
        cr = sort(filter(r -> r.cell === c, rows); by = r -> r.step)
        steps = [r.step for r in cr]
        aucs  = [r.auc  for r in cr]
        pl = plateau_onset(steps, aucs)
        push!(out, (cell = c, n = length(cr), max_auc = pl.max_auc, S = pl.S,
                    auc_at_S = pl.auc_at_S, sustained = pl.sustained,
                    final_step = cr[end].step, final_auc = cr[end].auc,
                    final_prec = cr[end].prec, max_ap = maximum(r.ap for r in cr)))
    end
    return out
end

function main()
    curve_path, manifest_path, out_path = parse_args(ARGS)
    rows = parse_curve(curve_path)
    cells = summarise(rows)

    manifest = load_manifest(manifest_path)
    assert_manifest(manifest)
    train_neg = count(r -> r.split === :train && r.label == 0, manifest)
    batch = CONTROLS.batch_size

    S_max = maximum(c.S for c in cells)
    rec   = recommend_budget(S_max, train_neg, batch)
    provisional = any(!c.sustained for c in cells)

    @printf("\nProbe summary  (curve %s)\n", basename(curve_path))
    @printf("%-4s %5s  %8s %8s %8s  %8s %8s %8s  %s\n",
            "cell", "evals", "maxAUC", "S", "AUC@S", "finAUC", "finP@.80", "maxAP", "plateau")
    for c in cells
        @printf("%-4s %5d  %8.4f %8d %8.4f  %8.4f %8.4f %8.4f  %s\n",
                String(c.cell), c.n, c.max_auc, c.S, c.auc_at_S,
                c.final_auc, c.final_prec, c.max_ap, c.sustained ? "held" : "NOT SETTLED")
    end
    @printf("\nbatch %d  ->  wide-pool epoch %d steps (%d train negatives / %d per batch)\n",
            batch, rec.epoch, train_neg, batch ÷ 2)
    @printf("S_max = %d   recommended total_steps = S_max + epoch = %d\n", S_max, rec.total)
    provisional && println("WARNING: at least one cell never settled within tol of its max — " *
                           "the probe budget is likely too short; treat total_steps as a lower bound.")

    open(out_path, "w") do io
        println(io, "# Convergence-probe summary\n")
        println(io, "Generated $(Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")) · ",
                "curve `$(basename(curve_path))` · batch $batch · wide-pool epoch $(rec.epoch) steps\n")
        println(io, "Rule (D29): per cell, S is the earliest step from which the trailing-mean ",
                "(w=3) dev AUC holds within 0.01 of that cell's smoothed max for 3 consecutive ",
                "evals; `total_steps = max(S) + one wide-pool epoch`, floored at one epoch.\n")
        println(io, "| cell | evals | max AUC | S | AUC@S | final AUC | final P\\@0.80 | max AP | plateau |")
        println(io, "|---|---|---|---|---|---|---|---|---|")
        for c in cells
            @printf(io, "| %s | %d | %.4f | %d | %.4f | %.4f | %.4f | %.4f | %s |\n",
                    String(c.cell), c.n, c.max_auc, c.S, c.auc_at_S,
                    c.final_auc, c.final_prec, c.max_ap, c.sustained ? "held" : "**not settled**")
        end
        println(io, "\n**S_max = $S_max**, wide-pool epoch = $(rec.epoch) steps ",
                "→ **recommended `total_steps = $(rec.total)`**.")
        provisional && println(io, "\n> Warning: at least one cell never settled within tol of its ",
                               "max — probe budget likely too short; total_steps is a lower bound.")
    end
    @printf("\nwrote %s\n", out_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
