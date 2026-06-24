#!/usr/bin/env julia
# probe_sensitivity.jl — robustness of the D29 total_steps read to the plateau knobs.
# Re-applies plateau_onset across a grid of (tol, window, hold) to the existing probe
# curve and reports S_max and total_steps (= S_max + one wide-pool epoch) for each, so
# the budget can be shown not to hinge on the investigator-chosen tolerances. Reuses the
# summariser's own parse_curve/plateau_onset (same code path that set the budget), not a
# reimplementation. Read-only over the curve; no manifest, no GPU.
#
#   julia --project=<harness> probe_sensitivity.jl [--curve CSV] [--epoch N]

include(joinpath(@__DIR__, "summarise_probe.jl"))   # parse_curve, plateau_onset, EXP (main guarded)

function smax(rows, cells; tol, window, hold)
    s = 0
    for c in cells
        cr = sort(filter(r -> r.cell === c, rows); by = r -> r.step)
        pl = plateau_onset([r.step for r in cr], [r.auc for r in cr];
                           tol = tol, window = window, hold = hold)
        s = max(s, pl.S)
    end
    return s
end

function sweep()
    curve = joinpath(EXP, "results", "probe_curve_b32.csv")
    epoch = 5069
    args = ARGS; i = 1
    while i <= length(args)
        a = args[i]
        if     a == "--curve"; curve = args[i + 1];          i += 2
        elseif a == "--epoch"; epoch = parse(Int, args[i + 1]); i += 2
        else error("unknown argument: $a")
        end
    end
    rows  = parse_curve(curve)
    cells = unique(r.cell for r in rows)
    @printf("%-6s %-7s %-5s  %8s  %12s\n", "tol", "window", "hold", "S_max", "total")
    for hold in (2, 3, 4), window in (1, 3, 5), tol in (0.005, 0.01, 0.02)
        sm = smax(rows, cells; tol = tol, window = window, hold = hold)
        @printf("%-6.3f %-7d %-5d  %8d  %12d\n", tol, window, hold, sm, sm + epoch)
    end
end

sweep()
