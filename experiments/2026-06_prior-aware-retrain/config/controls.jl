# Shared controls for the iteration-1 prior-aware retrain (S5). One source for
# everything held constant across the four cells in arms.jl — the data
# composition is the only thing that moves between them, so anything that isn't
# composition lives here and is referenced, never copied.
#
# The recipe is the DEPLOYED ml_trainer code (D25), not the GMD draft: plain
# Adam (no weight decay), plain BCE (no label smoothing), [0,1] input (no
# z-score), head dropout 0.3. The draft describes a different network; the code
# is what over-fired and what we promote back to, so the code defines the
# baseline. The schedule and the training length are NOT carried over verbatim
# from the deployed code — they are controls chosen for soundness once the
# factorial leaves the epoch/1:1 regime (D25, D26): one step-defined schedule
# applied identically to every run, the peak LR anchored to the deployed value.

const CONTROLS = (
    # Preprocessing: the Images N0f8 → [0,1] chain, single channel, 256×256.
    # No z-score — the deployed classifier feeds [0,1] (D25).
    input_size  = (256, 256),
    input_range = :unit,

    # Optimiser: plain Adam, no weight decay (deployed). Peak LR is the deployed
    # 4e-4 — the one free scalar, anchored rather than re-tuned. Held at 4e-4
    # under the batch-32 reduction: Adam is far less batch-sensitive than SGD, and
    # the convergence probe is where any LR instability would show (D27).
    optimiser    = :adam,
    weight_decay = 0.0,
    peak_lr      = 4e-4,

    # Schedule: cosine decay with a short linear warmup, defined over total_steps.
    # warmup_frac is a conventional short warmup for Adam+BN stability; low
    # sensitivity, and the only discretionary knob in the schedule.
    lr_schedule = :cosine_warmup,
    warmup_frac = 0.05,

    # Batch 32, fixed 1:1 pos:neg composition in every cell so BatchNorm sees the
    # same per-batch class mix and size across all four cells (D26's comparability
    # requirement, which holds at any uniform size). The deployed config's 128
    # OOMs on the L4 — a single backward holds ~22 GiB of cuDNN convolution
    # workspace (not activations: the ~34k-param net's activations are ≈2 GiB at
    # 128), over the 23 GiB card. Measured: 64 → 20.6 GiB (89%, too tight once the
    # batch-256 dev-scoring forward is resident), 32 → 15.2 GiB (66%), 16 → 9.2 GiB.
    # 128 was an inherited config value, not a cross-cell control, so the drop is
    # sound (D27). No gradient accumulation — it would split BatchNorm across
    # micro-batches, defeating the fixed-composition control.
    batch_size        = 32,
    batch_composition = (1, 1),

    # The effective training prior is realised only by a class-weighted loss,
    # never by the negative draw, so ratio and variety stay orthogonal (D26).
    prior_realisation = :loss_weight,

    # Architecture-fixed in model.jl, recorded for completeness — not a knob.
    head_dropout    = 0.3f0,
    label_smoothing = 0.0,

    # Augmentation off across all cells (D15; rationale corrected by D25).
    augmentation = :off,

    # One fixed step budget, equal across all 20 runs, set by the S6 convergence
    # probe (large enough that the wide cells both plateau and traverse their
    # 81k-negative pool; at batch 32 a wide-pool epoch is ~5,069 steps). Unset here
    # on purpose — the probe fills it, and assert_runnable refuses to let a run
    # consume a nothing.
    total_steps = nothing,

    # Scoring at the operational prior (D05), never balanced.
    scoring_prior = 0.05,
)
