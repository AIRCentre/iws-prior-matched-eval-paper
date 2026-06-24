# eval.jl — scoring harness for the prior-matched evaluation (D05).
#
# The shared primitive is score_split: a testmode forward over a named split's
# tiles, returning (scores, labels). The metric primitives that read off it —
# roc_auc, average_precision, precision_at_recall — already live in metrics.jl,
# and the test sets are composed at the operational prior by construction (D05/D22),
# so nothing here reweights. The convergence probe scores :dev through this to find
# the plateau; the full eval (NVML inference energy, the lockbox-once headline, the
# three-number reporting axis) builds on the same primitive later.
#
# Like data.jl piece 2, this references gather_batch at runtime rather than at parse
# time, so it carries no include of its own — the consumer includes
# model.jl -> preprocess.jl -> data.jl before it.

using Lux

# Score every scene in a split. testmode is applied to a COPY of the state
# (Dropout off, BatchNorm reads its running stats), so the caller's training state
# is never mutated — score_split is safe to call mid-training from the probe hook.
# Scores and labels come back in manifest order within the split; batched so a whole
# split fits the card.
function score_split(model, ps, st, rows, store, split::Symbol;
                     device = gpu_device(), batch_size = 256)
    serials = [r.serial_id for r in rows if r.split === split]
    labels  = [r.label     for r in rows if r.split === split]
    isempty(serials) && error("split $split has no rows")

    st_test = Lux.testmode(st)
    scores  = Vector{Float32}(undef, length(serials))
    i = 1
    while i <= length(serials)
        j = min(i + batch_size - 1, length(serials))
        x = gather_batch(store, @view serials[i:j]) |> device
        ŷ, _ = model(x, ps, st_test)
        scores[i:j] = vec(ŷ) |> cpu_device()
        i = j + 1
    end
    return scores, labels
end
