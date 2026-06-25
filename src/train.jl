# train.jl — train one factorial cell at one seed over the deployed recipe (D25)
# on a fixed step budget (D26). Reads only the tile store and the loaded manifest:
# no DB, no bucket at train time. This is the unit both the convergence probe and
# the S7 driver call.
#
# The recipe is the deployed ml_trainer code, not the GMD draft: plain Adam, no
# weight decay, [0,1] input, the class-weighted BCE from losses.jl carrying the
# cell's effective prior. The schedule (cosine + short warmup) and the training
# length are the controls chosen for soundness once the factorial leaves the
# epoch/1:1 regime — peak LR anchored to the deployed 4e-4, length a fixed step
# budget applied identically to every run.
#
# total_steps is passed in, never read from CONTROLS here. The probe needs this
# loop before the budget exists, so the loop cannot depend on CONTROLS.total_steps;
# the assert_runnable() gate that refuses an unset budget lives in the S7 driver,
# and the probe supplies its own budget. So this file stays runnable pre-probe.
#
# Consumers include the chain before this file:
#   model.jl -> preprocess.jl -> data.jl -> losses.jl -> train.jl

using Lux, Optimisers, Zygote, LuxCUDA, StableRNGs
using Printf, Dates

# Linear warmup 0 -> peak over the first warmup_frac of the budget, then either
# cosine decay peak -> 0 over the remainder (:cosine_warmup, the production runs) or
# hold at peak (:warmup_constant, the convergence probe — so the dev-AUC plateau
# reflects intrinsic convergence at a fixed LR, not the LR annealing to 0, D28).
# All-Float32 so the optimiser eta does not get silently promoted.
function lr_at(step::Integer, total_steps::Integer; peak::Real, warmup_frac::Real,
               schedule::Symbol = :cosine_warmup)
    warmup = max(1, round(Int, warmup_frac * total_steps))
    if step <= warmup
        return Float32(peak) * Float32(step) / Float32(warmup)
    end
    schedule === :warmup_constant && return Float32(peak)
    schedule === :cosine_warmup || error("unknown schedule $schedule")
    prog = (step - warmup) / max(1, total_steps - warmup)
    return Float32(peak) * 0.5f0 * (1f0 + Float32(cos(π * prog)))
end

# The loss weights for a cell, read off the manifest's train split — the FULL
# train counts (4466 / 81104), not the cell's drawn pool. This is deliberate and
# load-bearing: the effective prior is the ratio axis only, so an operational cell
# targets pi = 4466/85570 whether its variety is narrow or wide. Recomputing pi
# from a narrow pool would collapse it to 0.5 and make E indistinguishable from A,
# destroying the H1 isolation. Variety-invariant by construction (arm.variety is
# never consulted here), keeping the manifest the single source of truth for pi.
function cell_weights(arm, rows)
    npos = count(r -> r.split === :train && r.label == 1, rows)
    nneg = count(r -> r.split === :train && r.label == 0, rows)
    π = effective_prior(arm.ratio, npos, nneg)
    return class_weights(π), π
end

# Steps to draw every negative in the pool at least once at the given batch rate.
min_steps_for_traversal(n_neg_pool::Integer; n_neg_per_batch::Integer = 64) =
    cld(n_neg_pool, n_neg_per_batch)

# Only the wide cells must traverse their whole negative pool inside the budget;
# narrow cells are sized to the positives and cycle many times over (D26). The
# ClassQueue cycles the full pool once per epoch, so coverage reduces to a budget
# check: total_steps must reach at least one negative epoch.
function assert_traversal(arm, n_neg_pool::Integer, total_steps::Integer;
                          n_neg_per_batch::Integer = 64)
    arm.variety === :wide || return true
    need = min_steps_for_traversal(n_neg_pool; n_neg_per_batch = n_neg_per_batch)
    total_steps >= need ||
        error("wide cell needs >= $need steps to traverse $n_neg_pool negatives " *
              "at $n_neg_per_batch/batch, got $total_steps")
    return true
end

# The platform envelope names its length field 'epochs'; this regime is
# step-budgeted, so we record the step count there and keep the real per-step
# provenance (lr, loss, throughput) in train_log.csv. val_loss is NaN by design —
# train.jl does no scoring, eval.jl owns every reported number.
function _write_checkpoint(path, model, tstate, train_loss, total_steps)
    ps_cpu = tstate.parameters |> cpu_device()
    st_cpu = tstate.states |> cpu_device()
    created = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
    bytes = serialize_model(model, ps_cpu, st_cpu,
                            (train_loss = train_loss, val_loss = NaN32,
                             epochs_run = total_steps),
                            created)
    write(path, bytes)
    return path
end

# Train one cell. peak and warmup_frac are required (no CONTROLS dependency in
# src/), so the test passes literals and the probe/driver pass CONTROLS values.
# model_fn is the architecture constructor (zero-arg, returns a Lux layer); it
# defaults to SAR_CNN so the iteration-1 anchor reproduces unchanged, and lets
# iteration-2 try a candidate net down the identical path (A3).
# device is injectable: the box has a GPU, so the CPU gating test must pass
# cpu_device() explicitly or it would grab the card. eval_hook/eval_every are an
# optional probe instrument: when set, eval_hook(step, model, ps, st) is called on
# cadence; the production runs leave them off (defaults nothing/0) and the loop is
# byte-for-byte the same as before.
function train_cell(rows, store, arm, seed; total_steps, out_dir, peak, warmup_frac,
                    schedule = :cosine_warmup, model_fn = SAR_CNN,
                    device = gpu_device(), batch_size = 128,
                    log_every = 50, ckpt_every = 0,
                    eval_hook = nothing, eval_every = 0)
    total_steps > 0 || error("total_steps must be positive")
    mkpath(out_dir)

    pools = resolve_pools(rows, arm, seed)
    n_pos_pool = length(pools.positives)
    n_neg_pool = length(pools.negatives)
    assert_traversal(arm, n_neg_pool, total_steps; n_neg_per_batch = batch_size ÷ 2)

    (w_pos, w_neg), eff_prior = cell_weights(arm, rows)
    sampler = BalancedSampler(pools.positives, pools.negatives, seed; batch_size = batch_size)

    model = model_fn()
    ps, st = Lux.setup(StableRNG(seed), model)   # same init across cells at a seed; data is the only mover
    ps = ps |> device
    st = st |> device
    tstate = Lux.Training.TrainState(model, ps, st, Optimisers.Adam(Float32(peak)))

    # Constants (the weights) close over the objective; they are not differentiated.
    objective(m, p, s, (x, y)) = begin
        ŷ, s = m(x, p, s)
        return weighted_bce(ŷ, y; w_pos = w_pos, w_neg = w_neg), s, (;)
    end

    logpath = joinpath(out_dir, "train_log.csv")
    open(logpath, "w") do io
        println(io, "step,lr,loss,tiles_per_s")
    end

    window = Float32[]
    t_win  = time()
    recent = NaN32
    for step in 1:total_steps
        x, y = next_batch!(sampler, store)
        x = x |> device
        y = y |> device
        lr = lr_at(step, total_steps; peak = peak, warmup_frac = warmup_frac, schedule = schedule)
        Optimisers.adjust!(tstate.optimizer_state, lr)
        _, loss, _, tstate = Lux.Training.single_train_step!(AutoZygote(), objective, (x, y), tstate)
        push!(window, Float32(loss))
        if step % log_every == 0 || step == total_steps
            el = time() - t_win
            recent = sum(window) / length(window)
            @printf("  step %6d/%-6d  lr %.3e  loss %.5f  %.1f tiles/s\n",
                    step, total_steps, lr, recent, length(window) * batch_size / max(el, eps()))
            open(logpath, "a") do io
                @printf(io, "%d,%.6g,%.6g,%.1f\n",
                        step, lr, recent, length(window) * batch_size / max(el, eps()))
            end
            empty!(window)
            t_win = time()
        end
        if ckpt_every > 0 && step % ckpt_every == 0
            _write_checkpoint(joinpath(out_dir, "ckpt_step$(step).jld2"),
                              model, tstate, recent, total_steps)
        end
        if eval_hook !== nothing && eval_every > 0 &&
           (step % eval_every == 0 || step == total_steps)
            eval_hook(step, model, tstate.parameters, tstate.states)
        end
    end

    _write_checkpoint(joinpath(out_dir, "model.jld2"), model, tstate, recent, total_steps)

    return (model = model, ps = tstate.parameters, st = tstate.states,
            summary = (; arm, seed, total_steps, eff_prior, w_pos, w_neg,
                       n_pos_pool, n_neg_pool, final_loss = recent))
end
