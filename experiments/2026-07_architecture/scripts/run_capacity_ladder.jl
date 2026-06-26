#!/usr/bin/env julia
# run_capacity_ladder.jl — A5b: the iteration-2 capacity ladder (iws-11, D41). Two
# pre-registered width rungs (models/candidates.jl) — width3 (m=3, 290,657 params, at
# the draft net's scale) and width4 (m=4, 512,449) — at seeds 11/23/41/59/83, on the
# inherited cell-D data composition
# (wide negative pool, balanced effective prior via the class-weighted loss on
# fixed 1:1 batches, D26/D34) and the iteration-1 apparatus wholesale: the frozen
# interpolation split (pin 20260621T120557Z, D24), CONTROLS (batch 32, 30000 steps,
# peak 4e-4), operational-prior dev scoring. Architecture is the only thing that
# moves. Dev only — the lockbox is A7 and never appears here.
#
# The anchor is the deployed SAR_CNN, already scored in iteration-1 as cell D; it is
# NOT re-run here (D38). The ladder comparison (compare_ladder.jl) seed-pairs each
# candidate against those existing D scores in the iteration-1 runs dir.
#
# Same resumable contract as run_factorial.jl: each run persists model.jld2,
# scores_dev.csv and one appended metrics.csv row, the row written LAST, so a kill
# costs at most the in-flight run. plan_runs keys resumption on that row.
#
# Rung-major, ascending capacity: width3 then width4. Both reuse the SAR_CNN struct
# (no novel serialize type, unlike A5's dilated canary), and width4 is the heavier
# train-time footprint — its fit at batch 32 is the mem-probe pre-flight, not assumed.
#
#   julia --project=<harness> run_capacity_ladder.jl [--dry-run] [--smoke]
#         [--runs-dir DIR] [--manifest CSV] [--store DIR]
#
# Runs under the harness env (Optimisers/Zygote/LuxCUDA), not the analysis env. GPU
# by default.

using Printf, Dates, JLD2

const HERE = @__DIR__
const EXP2 = normpath(joinpath(HERE, ".."))               # experiments/2026-07_architecture
const ROOT = normpath(joinpath(EXP2, "..", ".."))         # lab repo root
const EXP1 = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")
const MANIFEST_PIN = "20260621T120557Z"

include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(EXP2, "models", "candidates.jl"))         # needs SAR_CNN/ConvBlock from model.jl
include(joinpath(ROOT, "src", "preprocess.jl"))
include(joinpath(ROOT, "src", "data.jl"))
include(joinpath(ROOT, "src", "losses.jl"))
include(joinpath(ROOT, "src", "metrics.jl"))
include(joinpath(ROOT, "src", "serialize.jl"))
include(joinpath(ROOT, "src", "eval.jl"))
include(joinpath(ROOT, "src", "train.jl"))
include(joinpath(EXP1, "config", "controls.jl"))           # CONTROLS — inherited unchanged
include(joinpath(EXP1, "config", "arms.jl"))               # SEEDS, ARMS (cell D is the arm)

# metrics.csv field count (eval.jl write_run_record header); a line that does not
# split into this many fields is a torn append from an interrupted run, not a
# completion, and is skipped rather than trusted.
const METRICS_NCOL = 22

# The candidate rungs (A5b, D41). The anchor (deployed SAR_CNN) is not here (D38).
# Tuple order is run order: ascending capacity, width3 then width4.
const RUNGS = (
    ("width3", width3_net),
    ("width4", width4_net),
)

# Cell D: wide variety, balanced effective prior — the iteration-1 winner-baseline
# and the fixed data composition for the whole ladder (D26, D34).
const LADDER_ARM = ARMS.D

# Eval batch 128, not the factorial's 256. The width rungs' larger channel counts
# raise the batch-32 training peak (mem-probe per rung, pre-flight); eval runs after
# training from a fresh checkpoint with the pool freed, and eval batch size is a pure
# memory/speed knob (testmode, running-BN stats, per-sample independent), so 128
# changes no score and keeps the post-train scoring forward clear of the card.
const EVAL_BATCH = 128

# The run list minus anything already recorded — rung-major, so a rung's five seeds
# complete before the next rung starts. A (rung, seed) is dropped iff metrics.csv
# holds a well-formed dev row for it. rungs/seeds are injectable so the gating test
# drives this without the configs.
function plan_runs(runs_dir; rungs = first.(RUNGS), seeds = collect(SEEDS))
    todo = [(rung, seed) for rung in rungs for seed in seeds]
    done = Set{Tuple{String,Int}}()
    metrics = joinpath(runs_dir, "metrics.csv")
    if isfile(metrics)
        for (i, line) in enumerate(eachline(metrics))
            i == 1 && continue                            # header
            isempty(strip(line)) && continue
            f = split(line, ',')
            length(f) == METRICS_NCOL || continue         # torn / malformed
            f[3] == "dev" || continue
            push!(done, (String(f[1]), parse(Int, strip(f[2]))))
        end
    end
    return [(r, s) for (r, s) in todo if !((String(r), s) in done)]
end

function parse_args(args)
    runs_dir = joinpath(EXP2, "results", "runs")
    manifest = joinpath(EXP1, "manifest", "split_manifest_$(MANIFEST_PIN).csv")
    store    = "/config/projects/iws-classifier/tilestore"
    smoke    = false
    dryrun   = false
    i = 1
    while i <= length(args)
        a = args[i]
        if     a == "--runs-dir"; runs_dir = args[i + 1]; i += 2
        elseif a == "--manifest"; manifest = args[i + 1]; i += 2
        elseif a == "--store";    store    = args[i + 1]; i += 2
        elseif a == "--smoke";    smoke  = true; i += 1
        elseif a == "--dry-run";  dryrun = true; i += 1
        else error("unknown argument: $a")
        end
    end
    return runs_dir, manifest, store, smoke, dryrun
end

function main()
    runs_dir, manifest_path, store_dir, smoke, dryrun = parse_args(ARGS)
    assert_runnable()                                     # refuses an unset/zero step budget (D26)

    rows = load_manifest(manifest_path)
    assert_manifest(rows)

    todo = plan_runs(runs_dir)
    @info "ladder" total = length(SEEDS) * length(RUNGS) pending = length(todo) runs_dir
    for (r, s) in todo
        @printf("  pending: %s seed %d\n", r, s)
    end
    dryrun && return
    if isempty(todo)
        @info "nothing to run — every rung already recorded"
        return
    end

    store = open_tilestore(store_dir)                     # only map the store once there is work
    assert_store(store, rows)
    harness_sha = readchomp(`git -C $ROOT rev-parse --short HEAD`)
    fns = Dict(RUNGS)

    smoke && (todo = todo[1:1])
    @info "running" n = length(todo) harness_sha total_steps = CONTROLS.total_steps eval_batch = EVAL_BATCH

    for (rung, seed) in todo
        out_dir = joinpath(runs_dir, "$(rung)_seed$(seed)")
        t0 = time()
        @info "run start" rung seed
        train_cell(rows, store, LADDER_ARM, seed;
                   total_steps = CONTROLS.total_steps, out_dir = out_dir,
                   peak = Float32(CONTROLS.peak_lr),
                   warmup_frac = Float32(CONTROLS.warmup_frac),
                   batch_size = CONTROLS.batch_size,
                   model_fn = fns[rung], log_every = 200)
        # The final checkpoint write moves ps/st to CPU, freeing the GPU arrays;
        # eval'ing the live training state then trips a freed-reference error in
        # BatchNorm. Eval from the freshly written checkpoint — fresh GPU arrays, and
        # the durable model.jld2 lands before the metrics row (run_factorial.jl).
        GC.gc()
        CUDA.reclaim()
        dev = gpu_device()
        ck = jldopen(joinpath(out_dir, "model.jld2"), "r")
        model = ck["model"]; ps = ck["ps"] |> dev; st = ck["st"] |> dev
        close(ck)
        bundle = evaluate_model(model, ps, st, rows, store, :dev; batch_size = EVAL_BATCH)
        write_run_record(out_dir, bundle,
                         (cell = rung, seed = seed, total_steps = CONTROLS.total_steps,
                          harness_sha = harness_sha, manifest_pin = MANIFEST_PIN))
        @printf("  [%s seed %d] dev AUC %.4f  p@r0.80 %.4f  op-F1 %.4f  (%.1f min)\n",
                rung, seed, bundle.auc, bundle.operational.precision,
                bundle.operational.f1, (time() - t0) / 60)
    end
    @info "done (this invocation)" ran = length(todo)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
