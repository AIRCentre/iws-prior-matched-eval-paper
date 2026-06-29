#!/usr/bin/env julia
# pin_deploy.jl - pin the deploy artefact for the promoted gem head before the lockbox
# read (iws-12 -> iws-13, D45). Records the pre-read commitment: the median-dev-precision
# seed at the recall-0.80 ranking floor, and that seed's operating threshold as the
# validator-queue confidence_min recommendation - a band setting, NOT a predict() recut
# (iws-2). Reuses src/metrics.jl precision_at_recall(floor=0.80), the same primitive that
# produced head_ladder_band.csv, and asserts every seed's recomputed precision against that
# committed band before selecting, so the pin and the AH2 read cannot drift apart. Dev only,
# CPU, analysis env. Value lands in results/deploy_pin.json; D45 points here.
#
#   julia --project=<iter3 analysis> pin_deploy.jl

using CSV, DataFrames, Statistics, JSON3, Dates

const HERE   = @__DIR__
const EXP3   = normpath(joinpath(HERE, ".."))
const ROOT   = normpath(joinpath(EXP3, "..", ".."))
const RUNS   = joinpath(EXP3, "results", "runs")
const BAND   = joinpath(EXP3, "results", "head_ladder_band.csv")
const OUT    = joinpath(EXP3, "results", "deploy_pin.json")
const SEEDS  = [11, 23, 41, 59, 83]
const HFLOOR = 0.80
const MODEL  = "gem"
const PIN    = "20260621T120557Z"

include(joinpath(ROOT, "src", "metrics.jl"))   # precision_at_recall

# the recall-floor operating point for one seed's dev scores
function seed_op(scores, labels)
    pr = precision_at_recall(scores, labels; floor = HFLOOR)
    return (precision = pr.precision, recall = pr.recall, threshold = pr.threshold)
end

# median-by-precision over the five seeds, ties broken by seed id so the pick is
# reproducible. Returns the chosen row's index into `rows`.
function median_index(rows)
    length(rows) == length(SEEDS) ||
        error("median_index expects $(length(SEEDS)) seeds, got $(length(rows))")
    order = sortperm(rows; by = r -> (r.precision, r.seed))
    return order[cld(length(order), 2)]
end

# the committed gem band precision at the floor, per seed - the join-guard target
function band_precision()
    df = CSV.read(BAND, DataFrame)
    g = df[(df.model .== MODEL) .& (df.recall_floor .== HFLOOR), :]
    return Dict(r.seed => r.precision for r in eachrow(g))
end

function main()
    bandp = band_precision()
    rows = NamedTuple[]
    for s in SEEDS
        df = CSV.read(joinpath(RUNS, "$(MODEL)_seed$(s)", "scores_dev.csv"), DataFrame)
        op = seed_op(Float64.(df.score), Int.(df.label))
        haskey(bandp, s) || error("band CSV missing $MODEL seed $s")
        abs(op.precision - bandp[s]) < 1e-9 ||
            error("seed $s: recomputed p@$(HFLOOR) $(op.precision) != band $(bandp[s]) - scores/band drift")
        push!(rows, merge((seed = s,), op))
    end

    chosen = rows[median_index(rows)]
    sha = try readchomp(`git -C $ROOT rev-parse --short HEAD`) catch; "unknown" end

    out = (
        generated      = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        generator      = "scripts/pin_deploy.jl",
        harness_sha    = sha,
        manifest_pin   = PIN,
        model          = MODEL,
        metric         = "src/metrics.jl precision_at_recall(floor=$(HFLOOR))",
        selection_rule = "median dev precision@recall-$(HFLOOR) across seeds $(SEEDS); " *
                         "ties broken by seed id. The operating threshold is that seed's " *
                         "confidence_min for the validator queue (band recommendation, not a predict() cut).",
        recall_floor       = HFLOOR,
        chosen_seed        = chosen.seed,
        confidence_min     = chosen.threshold,
        precision_at_floor = chosen.precision,
        recall_at_floor    = chosen.recall,
        per_seed           = rows,
    )
    open(OUT, "w") do io; JSON3.pretty(io, out) end
    println("deploy pin: seed ", chosen.seed, "  confidence_min ", round(chosen.threshold, digits = 6),
            "  p@", HFLOOR, " ", round(chosen.precision, digits = 4),
            "  recall ", round(chosen.recall, digits = 4))
    println("wrote ", relpath(OUT, ROOT))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
