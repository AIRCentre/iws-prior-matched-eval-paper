# Gating test for train.jl (S6, iws-1). CPU-only, no DB, no bucket — a tiny
# in-memory tile store stands in for the real one. Checks the things a miswire
# would silently corrupt across the factorial:
#   - the loss actually falls on a separable batch (grad + update + schedule wired);
#   - lr_at has the right shape (warmup ramp, peak at the warmup end, 0 at the last step);
#   - the prior wiring reads the train-split counts and is variety-invariant (the
#     decoupling that keeps E distinct from A);
#   - the wide-pool traversal gate fires on too small a budget and passes at one epoch;
#   - CPU determinism: same seed -> identical final parameters (GPU is not asserted
#     bit-identical, by design D26 — its nondeterminism is the within-cell variance).
#
#   julia --project=<harness> experiments/2026-06_prior-aware-retrain/scripts/test_train.jl

using Test, Lux, Optimisers

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
include(joinpath(SRC, "model.jl"))        # SAR_CNN, INPUT_SIZE
include(joinpath(SRC, "preprocess.jl"))    # stack_tiles, Tile
include(joinpath(SRC, "data.jl"))          # ManifestRow, TileStore, resolve_pools, BalancedSampler
include(joinpath(SRC, "losses.jl"))        # class_weights, effective_prior, weighted_bce
include(joinpath(SRC, "serialize.jl"))     # serialize_model (checkpoint envelope)
include(joinpath(SRC, "train.jl"))         # the unit under test

# A store with no file behind it: positives are all-ones tiles, negatives all-zeros,
# so the batch is trivially separable and a working loop must drive the loss down.
function tiny_store(n_pos, n_neg)
    n = n_pos + n_neg
    serials = collect(1:n)
    blob = Array{Float32,3}(undef, 256, 256, n)
    for k in 1:n_pos;       blob[:, :, k] .= 1f0; end
    for k in n_pos+1:n;     blob[:, :, k] .= 0f0; end
    index = Dict(s => k for (k, s) in enumerate(serials))
    return TileStore(blob, serials, index)
end

train_rows(n_pos, n_neg) =
    vcat([ManifestRow(s, 1, :train, false) for s in 1:n_pos],
         [ManifestRow(s, 0, :train, false) for s in n_pos+1:n_pos+n_neg])

@testset "lr_at schedule" begin
    ts, peak, wf = 1000, 4f-4, 0.05
    @test lr_at(50, ts; peak = peak, warmup_frac = wf) ≈ peak           # peak at warmup end
    @test lr_at(1,  ts; peak = peak, warmup_frac = wf) ≈ peak / 50      # linear ramp in
    @test lr_at(ts, ts; peak = peak, warmup_frac = wf) ≈ 0f0 atol = 1f-7  # cosine to 0 at the end
    @test lr_at(300, ts; peak = peak, warmup_frac = wf) >
          lr_at(700, ts; peak = peak, warmup_frac = wf)                 # monotone decay after peak
end

@testset "lr_at :warmup_constant (probe schedule)" begin
    ts, peak, wf = 1000, 4f-4, 0.05
    @test lr_at(1,   ts; peak = peak, warmup_frac = wf, schedule = :warmup_constant) ≈ peak / 50
    @test lr_at(50,  ts; peak = peak, warmup_frac = wf, schedule = :warmup_constant) ≈ peak
    @test lr_at(500, ts; peak = peak, warmup_frac = wf, schedule = :warmup_constant) ≈ peak   # held, not decayed
    @test lr_at(ts,  ts; peak = peak, warmup_frac = wf, schedule = :warmup_constant) ≈ peak
    @test_throws ErrorException lr_at(500, ts; peak = peak, warmup_frac = wf, schedule = :bogus)
end

@testset "prior wiring is variety-invariant" begin
    rows = train_rows(3, 57)   # pi_operational = 3/60, regardless of variety
    for v in (:narrow, :wide)
        w_op, π_op = cell_weights((variety = v, ratio = :operational), rows)
        @test π_op ≈ 3 / 60
        @test w_op == class_weights(3 / 60)
        w_ba, π_ba = cell_weights((variety = v, ratio = :balanced), rows)
        @test π_ba == 0.5
        @test w_ba == (w_pos = 1.0, w_neg = 1.0)
    end
    @test cell_weights((variety = :narrow, ratio = :operational), rows) ==
          cell_weights((variety = :wide,   ratio = :operational), rows)
end

@testset "wide-pool traversal gate" begin
    @test min_steps_for_traversal(81104; n_neg_per_batch = 64) == cld(81104, 64)
    wide = (variety = :wide, ratio = :balanced)
    @test assert_traversal(wide, 81104, cld(81104, 64)) == true
    @test_throws ErrorException assert_traversal(wide, 81104, 10)
    @test assert_traversal((variety = :narrow, ratio = :operational), 4466, 1) == true  # exempt
end

@testset "loss falls on a separable batch" begin
    store = tiny_store(8, 8)
    rows  = train_rows(8, 8)
    out   = mktempdir()
    r = train_cell(rows, store, (variety = :wide, ratio = :balanced), 11;
                   total_steps = 60, out_dir = out, peak = 1f-2, warmup_frac = 0.1,
                   device = cpu_device(), batch_size = 8, log_every = 1)
    @test r.summary.final_loss < 0.6f0                 # below the 0.693 chance level
    @test isfile(joinpath(out, "model.jld2"))
end

@testset "CPU determinism: same seed, same parameters" begin
    store = tiny_store(8, 8)
    rows  = train_rows(8, 8)
    arm   = (variety = :wide, ratio = :balanced)
    kw = (total_steps = 20, peak = 1f-3, warmup_frac = 0.1,
          device = cpu_device(), batch_size = 8, log_every = 100)
    r1 = train_cell(rows, store, arm, 11; out_dir = mktempdir(), kw...)
    r2 = train_cell(rows, store, arm, 11; out_dir = mktempdir(), kw...)
    θ1, _ = Optimisers.destructure(r1.ps)
    θ2, _ = Optimisers.destructure(r2.ps)
    @test θ1 == θ2
end

# --- A3: the model_fn injection path -----------------------------------------
# A throwaway architecture, deliberately not SAR_CNN and not a real candidate (those
# are pre-registered in A4). One strided conv, the shared global average, a sigmoid
# head: 256x256x1 -> (1, N), the only output contract train_cell needs.
tiny_net() = Chain(Conv((7, 7), 1 => 4, relu; stride = (4, 4), pad = 3),
                   AggBlock(),
                   Dense(4 => 1, sigmoid))

@testset "model_fn defaults to SAR_CNN" begin
    store = tiny_store(4, 4); rows = train_rows(4, 4)
    r = train_cell(rows, store, (variety = :wide, ratio = :balanced), 11;
                   total_steps = 1, out_dir = mktempdir(), peak = 1f-3, warmup_frac = 0.1,
                   device = cpu_device(), batch_size = 8, log_every = 100)
    @test r.model isa SAR_CNN
end

@testset "model_fn injects a non-SAR_CNN architecture" begin
    # contract check first - the candidate maps a 256x256x1 batch to (1, N) in [0,1]
    m = tiny_net()
    ps, st = Lux.setup(StableRNG(11), m)
    yhat, _ = m(zeros(Float32, 256, 256, 1, 2), ps, st)
    @test size(yhat) == (1, 2)
    @test all(0f0 .<= yhat .<= 1f0)

    store = tiny_store(8, 8); rows = train_rows(8, 8); out = mktempdir()
    r = train_cell(rows, store, (variety = :wide, ratio = :balanced), 11;
                   total_steps = 60, out_dir = out, peak = 1f-2, warmup_frac = 0.1,
                   device = cpu_device(), batch_size = 8, log_every = 100,
                   model_fn = tiny_net)
    @test !(r.model isa SAR_CNN)
    @test r.summary.final_loss < 0.6f0            # the injected net learns it too
    @test isfile(joinpath(out, "model.jld2"))     # generic serialize round-trips a non-SAR_CNN model
end
