#!/usr/bin/env julia
# gem_f1.jl - F1 for the promoted gem head, with provenance (iws-12, AH3 / interim-bar
# disambiguation, D44). Reports, per seed and pooled: F1 at the recall-0.80 ranking operating
# point, and the max F1 over the dev PR sweep (the best operating point on the curve, which
# sits at higher recall). F1 0.90 is arithmetically unreachable at recall 0.80, so the
# max-F1 is what says how close any operating point gets to the F1 0.90 interim bar (GOALS).
# Reuses src/metrics.jl; dev only, CPU; analysis env. Values land in results/gem_f1.json;
# decisions.md (D44) and FINDINGS point here.
#
#   julia --project=<iter3 analysis> gem_f1.jl

using CSV, DataFrames, Statistics, JSON3, Dates

const HERE   = @__DIR__
const EXP3   = normpath(joinpath(HERE, ".."))
const ROOT   = normpath(joinpath(EXP3, "..", ".."))
const RUNS   = joinpath(EXP3, "results", "runs")
const OUT    = joinpath(EXP3, "results", "gem_f1.json")
const SEEDS  = [11, 23, 41, 59, 83]
const HFLOOR = 0.80

include(joinpath(ROOT, "src", "metrics.jl"))   # _sweep, precision_at_recall

# max F1 over the dev PR sweep (with its recall/precision) and F1 at the recall-floor point
function seed_f1(scores, labels)
    s = _sweep(scores, labels)
    f1 = [(p + r) > 0 ? 2p * r / (p + r) : 0.0 for (p, r) in zip(s.prec, s.rec)]
    k = argmax(f1)
    pr = precision_at_recall(scores, labels; floor = HFLOOR)
    f1_floor = (pr.precision + pr.recall) > 0 ?
               2 * pr.precision * pr.recall / (pr.precision + pr.recall) : 0.0
    return (max_f1 = f1[k], max_f1_recall = s.rec[k], max_f1_precision = s.prec[k],
            f1_at_floor = f1_floor, precision_at_floor = pr.precision, recall_at_floor = pr.recall)
end

function main()
    rows = NamedTuple[]
    for s in SEEDS
        df = CSV.read(joinpath(RUNS, "gem_seed$(s)", "scores_dev.csv"), DataFrame)
        push!(rows, merge((seed = s,), seed_f1(Float64.(df.score), Int.(df.label))))
    end
    maxf1 = [r.max_f1 for r in rows]; f1fl = [r.f1_at_floor for r in rows]
    sha = try readchomp(`git -C $ROOT rev-parse --short HEAD`) catch; "unknown" end
    out = (generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
           generator = "scripts/gem_f1.jl", harness_sha = sha, recall_floor = HFLOOR,
           per_seed = rows,
           max_f1 = (mean = mean(maxf1), sd = std(maxf1)),
           f1_at_floor = (mean = mean(f1fl), sd = std(f1fl)))
    open(OUT, "w") do io; JSON3.pretty(io, out) end
    println("gem F1: max ", round(mean(maxf1), digits = 4), " (sd ", round(std(maxf1), digits = 4),
            "); at recall-", HFLOOR, " ", round(mean(f1fl), digits = 4))
    println("wrote ", relpath(OUT, ROOT))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
