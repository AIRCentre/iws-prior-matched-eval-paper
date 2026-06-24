#!/usr/bin/env julia
# run_factorial.jl — S7: the twenty-run 2x2 factorial (iws-1). Four cells
# A/C/D/E (D26) at seeds 11/23/41/59/83, on the fixed step budget the S6 probe
# set (total_steps = 30000, D29), under the deployed recipe over the frozen net
# (D25). Variety is the negative pool (narrow = per-seed nested subset, wide =
# full pool); ratio is the loss-weighted effective prior on a fixed 1:1 batch
# composition. Dev only — the lockbox is S10 and never appears in this file.
#
# Resumable by design: a ~4-hour job on one GPU will be interrupted at some point.
# Each run persists its own artefacts the moment it finishes — model.jld2,
# scores_dev.csv, and one appended row in the shared metrics.csv — so a kill costs
# at most the single in-flight run, never a completed one. plan_runs keys
# resumption on the metrics.csv row, which write_run_record appends LAST, after the
# scores file: a (cell, seed) carrying a row is done and is never re-executed (the
# runs are nondeterministic by design, D26, so re-running a finished one would
# silently replace it); one without a row is redone from scratch, overwriting any
# half-written model/scores cleanly. Keying on the scores file instead would skip a
# run that crashed between the scores write and the metrics append — scores present,
# no recorded result, a silent gap in the twenty.
#
#   julia --project=<harness> run_factorial.jl [--smoke] [--dry-run]
#         [--runs-dir DIR] [--manifest CSV] [--store DIR]
#
# Reads the tile store + manifest only; GPU by default.

using Printf, Dates, JLD2

const HERE = @__DIR__
const ROOT = normpath(joinpath(HERE, "..", "..", ".."))
const EXP  = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")
const MANIFEST_PIN = "20260621T120557Z"

include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(ROOT, "src", "preprocess.jl"))
include(joinpath(ROOT, "src", "data.jl"))
include(joinpath(ROOT, "src", "losses.jl"))
include(joinpath(ROOT, "src", "metrics.jl"))
include(joinpath(ROOT, "src", "serialize.jl"))
include(joinpath(ROOT, "src", "eval.jl"))
include(joinpath(ROOT, "src", "train.jl"))
include(joinpath(EXP, "config", "controls.jl"))
include(joinpath(EXP, "config", "arms.jl"))

# metrics.csv field count (eval.jl write_run_record header). A line that does not
# split into this many fields is a torn append from an interrupted run, not a
# completion record — skipped rather than trusted as a half-written row.
const METRICS_NCOL = 22

# The run list minus anything already recorded. Deterministic given the directory:
# seed-major over the cells, so a complete (noisy) A/C/D/E replicate lands after
# every four runs. A (cell, seed) is dropped iff metrics.csv holds a well-formed dev
# row for it. cells/seeds are injectable so the gating test drives this without the
# configs.
function plan_runs(runs_dir; cells = collect(keys(ARMS)), seeds = collect(SEEDS))
    todo = [(cell, seed) for seed in seeds for cell in cells]
    done = Set{Tuple{String,Int}}()
    metrics = joinpath(runs_dir, "metrics.csv")
    if isfile(metrics)
        for (i, line) in enumerate(eachline(metrics))
            i == 1 && continue                        # header
            isempty(strip(line)) && continue
            f = split(line, ',')
            length(f) == METRICS_NCOL || continue     # torn / malformed
            f[3] == "dev" || continue
            push!(done, (String(f[1]), parse(Int, strip(f[2]))))
        end
    end
    return [(c, s) for (c, s) in todo if !((String(c), s) in done)]
end

function parse_args(args)
    runs_dir = joinpath(EXP, "results", "runs")
    manifest = joinpath(EXP, "manifest", "split_manifest_$(MANIFEST_PIN).csv")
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
    assert_runnable()                                 # refuses an unset/zero step budget (D26)

    rows = load_manifest(manifest_path)
    assert_manifest(rows)

    todo = plan_runs(runs_dir)
    @info "factorial" total = length(SEEDS) * length(ARMS) pending = length(todo) runs_dir
    for (c, s) in todo
        @printf("  pending: %s seed %d\n", c, s)
    end
    dryrun && return
    if isempty(todo)
        @info "nothing to run — every cell already recorded"
        return
    end

    store = open_tilestore(store_dir)                 # only map the store once there is work
    assert_store(store, rows)
    harness_sha = readchomp(`git -C $ROOT rev-parse --short HEAD`)

    smoke && (todo = todo[1:1])                        # one run, eyeballed before the rest
    @info "running" n = length(todo) harness_sha total_steps = CONTROLS.total_steps

    for (cell, seed) in todo
        out_dir = joinpath(runs_dir, "$(cell)_seed$(seed)")
        t0 = time()
        @info "run start" cell seed
        train_cell(rows, store, ARMS[cell], seed;
                   total_steps = CONTROLS.total_steps, out_dir = out_dir,
                   peak = Float32(CONTROLS.peak_lr),
                   warmup_frac = Float32(CONTROLS.warmup_frac),
                   batch_size = CONTROLS.batch_size, log_every = 200)
        # train_cell's final checkpoint write moves ps/st to CPU, freeing the GPU
        # arrays; eval'ing the live training state then trips a freed-reference
        # error in BatchNorm. Eval from the freshly written checkpoint instead —
        # fresh GPU arrays, and the durable model.jld2 lands before the metrics row.
        GC.gc()
        CUDA.reclaim()
        dev = gpu_device()
        ck = jldopen(joinpath(out_dir, "model.jld2"), "r")
        model = ck["model"]; ps = ck["ps"] |> dev; st = ck["st"] |> dev
        close(ck)
        bundle = evaluate_model(model, ps, st, rows, store, :dev; batch_size = 256)
        write_run_record(out_dir, bundle,
                         (cell = cell, seed = seed, total_steps = CONTROLS.total_steps,
                          harness_sha = harness_sha, manifest_pin = MANIFEST_PIN))
        @printf("  [%s seed %d] dev AUC %.4f  p@r0.80 %.4f  op-F1 %.4f  (%.1f min)\n",
                cell, seed, bundle.auc, bundle.operational.precision,
                bundle.operational.f1, (time() - t0) / 60)
    end
    @info "done (this invocation)" ran = length(todo)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
