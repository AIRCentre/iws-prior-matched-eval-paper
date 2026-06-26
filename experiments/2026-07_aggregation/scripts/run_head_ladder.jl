#!/usr/bin/env julia
# run_head_ladder.jl - AH2: the iteration-3 aggregation-head ladder (iws-12, D42). The
# three pre-registered head rungs (AH1, models/candidates.jl) - attn2, gem, attn - at
# seeds 11/23/41/59/83, on the inherited cell-D data composition (wide negative pool,
# balanced effective prior via the class-weighted loss on fixed 1:1 batches, D26/D34)
# and the iteration-1/-2 apparatus wholesale: the frozen interpolation split
# (pin 20260621T120557Z, D24), CONTROLS (batch 32, 30000 steps, peak 4e-4),
# operational-prior dev scoring. The aggregation op is the only thing that moves - the
# three conv blocks and ClassifierBlock(128) are width(m=2), byte-identical across rungs.
# Dev only - the lockbox is AH4 and never appears here.
#
# The baseline is the promoted width net (m=2), already scored in iteration-2 (A5); it is
# NOT re-run here (D42). The ladder comparison (compare_head_ladder.jl) seed-pairs each
# head against those existing width scores in the iteration-2 runs dir.
#
# Same resumable contract as run_ladder.jl: each run persists model.jld2, scores_dev.csv
# and one appended metrics.csv row, the row written LAST, so a kill costs at most the
# in-flight run and every finished run survives. plan_runs keys resumption on that row.
#
# Rung-major, attn2 first: all three heads are new Lux types (GeMBlock/AttnPool/AttnPool2)
# and so novel serialize/reload paths; attn2 is the heaviest and the only two-layer head,
# so run 1 exercises the most complex path - a fail-fast canary for the whole batch.
#
#   julia --project=<harness> run_head_ladder.jl [--dry-run] [--smoke]
#         [--runs-dir DIR] [--manifest CSV] [--store DIR]
#
# Runs under the harness env (Optimisers/Zygote/LuxCUDA), not the analysis env. GPU
# by default.

using Printf, Dates, JLD2

const HERE = @__DIR__
const EXP3 = normpath(joinpath(HERE, ".."))               # experiments/2026-07_aggregation
const ROOT = normpath(joinpath(EXP3, "..", ".."))         # lab repo root
const EXP1 = joinpath(ROOT, "experiments", "2026-06_prior-aware-retrain")
const MANIFEST_PIN = "20260621T120557Z"

include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(EXP3, "models", "candidates.jl"))         # needs ConvBlock/ClassifierBlock from model.jl
include(joinpath(ROOT, "src", "preprocess.jl"))
include(joinpath(ROOT, "src", "data.jl"))
include(joinpath(ROOT, "src", "losses.jl"))
include(joinpath(ROOT, "src", "metrics.jl"))
include(joinpath(ROOT, "src", "serialize.jl"))
include(joinpath(ROOT, "src", "eval.jl"))
include(joinpath(ROOT, "src", "train.jl"))
include(joinpath(EXP1, "config", "controls.jl"))           # CONTROLS - inherited unchanged
include(joinpath(EXP1, "config", "arms.jl"))               # SEEDS, ARMS (cell D is the arm)

# metrics.csv field count (eval.jl write_run_record header); a line that does not
# split into this many fields is a torn append from an interrupted run, not a
# completion, and is skipped rather than trusted.
const METRICS_NCOL = 22

# The candidate head rungs (AH1, D42). The baseline (width m=2) is not here (D42).
# Tuple order is run order: attn2 first, the heaviest two-layer head, as the canary.
const RUNGS = (
    ("attn2", attn2_net),
    ("gem",   gem_net),
    ("attn",  attn_net),
)

# Cell D: wide variety, balanced effective prior - the iteration-1 winner-baseline
# and the fixed data composition for the whole ladder (D26, D34).
const LADDER_ARM = ARMS.D

# Eval batch 128, not the factorial's 256. The head backbone is width(m=2), whose
# batch-32 training peak (18471 MiB, A5) leaves ample headroom, and the attention score
# map is a single 32x32 channel - negligible. Eval batch size is a pure memory/speed
# knob (testmode, running-BN stats, per-sample independent), so 128 changes no score and
# keeps the post-train scoring forward clear of the card.
const EVAL_BATCH = 128

# The run list minus anything already recorded - rung-major, so a rung's five seeds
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
    runs_dir = joinpath(EXP3, "results", "runs")
    manifest = joinpath(EXP1, "manifest", "split_manifest_$(MANIFEST_PIN).csv")
    store    = "/config/projects/iws-classifier/tilestore"
    smoke    = false
    dryrun   = false
    steps    = nothing                                    # nothing -> CONTROLS.total_steps
    runs_dir_explicit = false
    i = 1
    while i <= length(args)
        a = args[i]
        if     a == "--runs-dir"; runs_dir = args[i + 1]; runs_dir_explicit = true; i += 2
        elseif a == "--manifest"; manifest = args[i + 1]; i += 2
        elseif a == "--store";    store    = args[i + 1]; i += 2
        elseif a == "--steps";    steps    = parse(Int, args[i + 1]); i += 2
        elseif a == "--smoke";    smoke  = true; i += 1
        elseif a == "--dry-run";  dryrun = true; i += 1
        else error("unknown argument: $a")
        end
    end
    # An overridden step budget must write to an explicit --runs-dir. plan_runs keys
    # resumption on the presence of a dev row, not its step count, so a short run left in
    # the canonical dir would mark that cell done and make the real launch skip it. Forcing
    # a scratch dir makes that contamination impossible. General: not coupled to --smoke.
    if steps !== nothing
        steps > 0 || error("--steps must be positive (got $steps)")
        runs_dir_explicit || error("--steps requires an explicit --runs-dir (refusing to write an off-budget run into the canonical runs dir)")
    end
    return runs_dir, manifest, store, smoke, dryrun, steps
end

function main()
    runs_dir, manifest_path, store_dir, smoke, dryrun, steps_override = parse_args(ARGS)
    total_steps = steps_override === nothing ? CONTROLS.total_steps : steps_override
    assert_runnable()                                     # refuses an unset/zero step budget (D26)

    rows = load_manifest(manifest_path)
    assert_manifest(rows)

    todo = plan_runs(runs_dir)
    @info "head ladder" total = length(SEEDS) * length(RUNGS) pending = length(todo) runs_dir
    for (r, s) in todo
        @printf("  pending: %s seed %d\n", r, s)
    end
    dryrun && return
    if isempty(todo)
        @info "nothing to run - every rung already recorded"
        return
    end

    store = open_tilestore(store_dir)                     # only map the store once there is work
    assert_store(store, rows)
    harness_sha = readchomp(`git -C $ROOT rev-parse --short HEAD`)
    fns = Dict(RUNGS)

    smoke && (todo = todo[1:1])
    @info "running" n = length(todo) harness_sha total_steps eval_batch = EVAL_BATCH

    # Warm the cuDNN conv-backward-data find cache on the (near-empty) card before any
    # model is resident. The find's one-time benchmark workspace would otherwise fire on
    # the first real backward at full memory pressure and OOM the attention heads, whose
    # steady-state footprint itself fits (mem_probe_heads_warm.jl). The cache is
    # per-process and the backbone is byte-identical across rungs (D42), so one warm-up at
    # the training batch covers every run in this invocation.
    warm_backbone_finds(gpu_device(), CONTROLS.batch_size)
    GC.gc()
    CUDA.reclaim()

    for (rung, seed) in todo
        out_dir = joinpath(runs_dir, "$(rung)_seed$(seed)")
        t0 = time()
        @info "run start" rung seed
        train_cell(rows, store, LADDER_ARM, seed;
                   total_steps = total_steps, out_dir = out_dir,
                   peak = Float32(CONTROLS.peak_lr),
                   warmup_frac = Float32(CONTROLS.warmup_frac),
                   batch_size = CONTROLS.batch_size,
                   model_fn = fns[rung], log_every = 200)
        # The final checkpoint write moves ps/st to CPU, freeing the GPU arrays;
        # eval'ing the live training state then trips a freed-reference error in
        # BatchNorm. Eval from the freshly written checkpoint - fresh GPU arrays, and
        # the durable model.jld2 lands before the metrics row (run_ladder.jl).
        GC.gc()
        CUDA.reclaim()
        dev = gpu_device()
        ck = jldopen(joinpath(out_dir, "model.jld2"), "r")
        model = ck["model"]; ps = ck["ps"] |> dev; st = ck["st"] |> dev
        close(ck)
        bundle = evaluate_model(model, ps, st, rows, store, :dev; batch_size = EVAL_BATCH)
        write_run_record(out_dir, bundle,
                         (cell = rung, seed = seed, total_steps = total_steps,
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
