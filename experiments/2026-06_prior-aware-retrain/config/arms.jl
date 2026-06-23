# The four cells of the iteration-1 factorial (S5), over the two data levers.
# Each cell is only a composition rule; the harness resolves it against the
# frozen split_manifest at load (counts live in the manifest, not here — single
# source of truth). Everything else is CONTROLS. Include after controls.jl.
#
# Axes (D02, D26):
#   variety — distinct verified negatives the cell may draw from.
#     :wide   = the full train-negative pool.
#     :narrow = a random nested subset of the wide pool, sized to the train
#               positive count, redrawn per seed — so the variety contrast is
#               "more of the same negatives", not "a different draw".
#   ratio — the effective training prior the loss optimises.
#     :balanced    = 1:1.
#     :operational = the train split's natural positive:negative (~1:18).
#
# The prior is realised by CONTROLS.prior_realisation (a class-weighted loss) on
# top of the fixed 1:1 batch composition, never by the draw — so the cells differ
# only in (distinct negatives seen, effective prior), cleanly crossed. The
# off-diagonal cells isolate each lever: D-A is variety at a fixed balanced prior
# (H2), E-A is the prior at minimal variety (H1).

# Five replicates per cell, the same set in every cell so contrasts pair by seed;
# 11 is the project's split seed. These are plain integers: every consumer builds
# a StableRNG(seed) (StableRNGs.jl, per D24), never the global RNG, since Base's
# default stream and shuffle/randperm can change between Julia versions. That
# fixes the data path (the narrow-subset draw, batch order) — not the GPU kernels,
# whose non-determinism is the within-cell variance the seeds are here to measure.
const SEEDS = (11, 23, 41, 59, 83)

const ARMS = (
    A = (variety = :narrow, ratio = :balanced,
         note = "deployed-recipe baseline; same-snapshot 1:1 retrain (the thing to beat)"),
    C = (variety = :wide,   ratio = :operational,
         note = "combined treatment: full variety trained at the operational prior"),
    D = (variety = :wide,   ratio = :balanced,
         note = "variety isolated at a fixed balanced prior — D-A estimates H2"),
    E = (variety = :narrow, ratio = :operational,
         note = "prior isolated at minimal variety — E-A estimates H1"),
)

# Structural self-check (S5). The behavioural tests — that the weighted loss
# actually realises the configured effective prior, and that the wide cells
# traverse their pool — are the gate on S6, not here.
function check_config()
    @assert length(SEEDS) == 5 "expected 5 seeds, got $(length(SEEDS))"
    @assert length(unique(SEEDS)) == 5 "seeds must be distinct"
    @assert length(ARMS) == 4 "expected 4 cells, got $(length(ARMS))"
    combos = [(ARMS[k].variety, ARMS[k].ratio) for k in keys(ARMS)]
    @assert length(unique(combos)) == 4 "the four cells must be distinct on (variety, ratio)"
    for k in keys(ARMS)
        a = ARMS[k]
        @assert a.variety in (:narrow, :wide) "$k: bad variety $(a.variety)"
        @assert a.ratio in (:balanced, :operational) "$k: bad ratio $(a.ratio)"
    end
    @assert CONTROLS.peak_lr > 0
    @assert CONTROLS.batch_size > 0
    @assert all(>(0), CONTROLS.batch_composition)
    @assert CONTROLS.prior_realisation === :loss_weight "prior must be weight-realised (D26)"
    @assert 0 <= CONTROLS.warmup_frac < 1
    return true
end

# Refuse to run before the convergence probe has set the step budget (D26).
function assert_runnable()
    check_config()
    @assert CONTROLS.total_steps !== nothing "total_steps is unset — run the S6 convergence probe first"
    @assert CONTROLS.total_steps > 0 "total_steps must be positive"
    return true
end
