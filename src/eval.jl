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

using Lux, Printf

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

# === reporting layer (D07): one operating point, both-prior projection ===

# Precision/recall/F1 at a target positive prior π from the prior-invariant TPR and FPR.
# recall is TPR (does not move with the prior); precision = π·TPR / (π·TPR + (1−π)·FPR).
# Lets one operating point — chosen on TPR, which is prior-free — be reported at any prior
# without resampling: exact in expectation, using every test scene (D07).
function project_metrics(tpr::Real, fpr::Real, π::Real)
    denom = π * tpr + (1 - π) * fpr
    prec  = denom == 0 ? 0.0 : π * tpr / denom
    rec   = float(tpr)
    f1    = (prec + rec) == 0 ? 0.0 : 2 * prec * rec / (prec + rec)
    return (; precision = prec, recall = rec, f1 = f1)
end

# Rates and the direct metrics at a fixed threshold. recall (TPR) and FPR are prior-free;
# the precision/F1 here are at the split's own composition — and the test splits are built
# at the operational ~5% prior (D05/D22), so these direct numbers ARE the operational-prior
# figures.
function _rates(scores, labels, threshold)
    c   = confusion(scores, labels, threshold)
    tpr = (c.tp + c.fn) == 0 ? 0.0 : c.tp / (c.tp + c.fn)
    fpr = (c.fp + c.tn) == 0 ? 0.0 : c.fp / (c.fp + c.tn)
    prc = (c.tp + c.fp) == 0 ? 0.0 : c.tp / (c.tp + c.fp)
    f1  = (prc + tpr) == 0 ? 0.0 : 2 * prc * tpr / (prc + tpr)
    return (tp = c.tp, fp = c.fp, tn = c.tn, fn = c.fn,
            tpr = tpr, fpr = fpr, precision = prc, recall = tpr, f1 = f1)
end

# Score a split and assemble the D07 reporting bundle. The operating point is chosen on
# this split at recall ≥ recall_floor (highest precision there, = min FPR, which is
# prior-invariant) UNLESS a threshold is passed — the S7 driver fixes the threshold on dev
# and hands it to the lockbox eval, so the headline set never picks its own operating point
# (the touch-the-lockbox-once discipline lives in the driver, not here). Operational figures
# read directly off the (5%-composed) split; balanced figures project the SAME operating
# point to π = 0.5. Raw per-scene (serial_id, score, label) ride along for persistence.
function evaluate_model(model, ps, st, rows, store, split::Symbol;
                        recall_floor::Real = 0.80, threshold = nothing,
                        device = gpu_device(), batch_size::Integer = 256)
    scores, labels = score_split(model, ps, st, rows, store, split;
                                 device = device, batch_size = batch_size)
    ids = [r.serial_id for r in rows if r.split === split]   # same filter/order as score_split
    auc = roc_auc(scores, labels)
    ap  = average_precision(scores, labels)
    t = threshold === nothing ?
        precision_at_recall(scores, labels; floor = recall_floor).threshold : threshold
    isnan(t) && error("no threshold reaches recall ≥ $recall_floor on :$split")
    r   = _rates(scores, labels, t)
    bal = project_metrics(r.tpr, r.fpr, 0.5)
    return (split = split, n = length(labels),
            n_pos = count(==(1), labels), n_neg = count(==(0), labels),
            auc = auc, ap = ap, threshold = float(t), tpr = r.tpr, fpr = r.fpr,
            operational = (precision = r.precision, recall = r.recall, f1 = r.f1),
            balanced = bal,
            confusion = (tp = r.tp, fp = r.fp, tn = r.tn, fn = r.fn),
            ids = ids, scores = scores, labels = labels)
end

# Persist a run: the raw per-scene scores (so any later metric or CI re-derives off disk
# rather than re-running the GPU) plus one appended row in a shared metrics.csv. CSV only,
# no new deps. provenance carries what eval cannot know on its own (cell, seed, the step
# budget, the harness git SHA, the manifest pin); the driver supplies it.
function write_run_record(run_dir, bundle, provenance)
    mkpath(run_dir)
    scores_path = joinpath(run_dir, "scores_$(bundle.split).csv")
    open(scores_path, "w") do io
        println(io, "serial_id,score,label")
        for (s, v, l) in zip(bundle.ids, bundle.scores, bundle.labels)
            @printf(io, "%d,%.6f,%d\n", s, v, l)
        end
    end
    metrics_path = joinpath(dirname(run_dir), "metrics.csv")
    fresh = !isfile(metrics_path)
    open(metrics_path, "a") do io
        fresh && println(io,
            "cell,seed,split,total_steps,n,n_pos,n_neg,auc,ap,threshold," *
            "op_precision,op_recall,op_f1,bal_precision,bal_recall,bal_f1," *
            "tp,fp,tn,fn,harness_sha,manifest_pin")
        @printf(io,
            "%s,%d,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%s,%s\n",
            string(provenance.cell), provenance.seed, string(bundle.split),
            provenance.total_steps, bundle.n, bundle.n_pos, bundle.n_neg,
            bundle.auc, bundle.ap, bundle.threshold,
            bundle.operational.precision, bundle.operational.recall, bundle.operational.f1,
            bundle.balanced.precision, bundle.balanced.recall, bundle.balanced.f1,
            bundle.confusion.tp, bundle.confusion.fp, bundle.confusion.tn, bundle.confusion.fn,
            string(provenance.harness_sha), string(provenance.manifest_pin))
    end
    return (scores = scores_path, metrics = metrics_path)
end
