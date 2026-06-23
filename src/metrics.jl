# Hand-rolled evaluation metrics. We score on test sets already composed at the
# operational prior (D05/D22), so nothing here reweights — precision, recall and the
# rest are read straight off the sample. The three that carry the study are roc_auc
# (prior-invariant, the H2 discrimination read), average_precision (the
# imbalance-appropriate summary), and precision_at_recall at the 0.80 floor (the
# decision-rule operating point, PLAN). Pure functions over (scores, labels) with no
# package behind them, so the definitions are ours to defend to a reviewer — in
# particular average_precision is the sklearn step-interpolated sum, not a trapezoidal
# PR-AUC, which over-reads under heavy imbalance.
#
# Convention throughout: scores are model probabilities in [0, 1], higher meaning more
# positive; labels are 0/1 with 1 the positive class.

"""
    roc_auc(scores, labels) -> Float64

Area under the ROC curve via the Mann–Whitney statistic with tie-corrected mean
ranks — the probability a random positive outscores a random negative, ties counting
half. Matches sklearn's roc_auc_score including the tie handling, with no threshold
sweep. Returns NaN when only one class is present (AUC is undefined there).
"""
function roc_auc(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer})
    length(scores) == length(labels) ||
        throw(DimensionMismatch("scores and labels differ in length"))
    pos = count(==(1), labels)
    neg = length(scores) - pos
    (pos == 0 || neg == 0) && return NaN
    r = mean_ranks(scores)
    sum_pos = 0.0
    @inbounds for i in eachindex(labels)
        labels[i] == 1 && (sum_pos += r[i])
    end
    return (sum_pos - pos * (pos + 1) / 2) / (pos * neg)
end

# Fractional ranks, 1-based, with tied values sharing the mean of the ranks they span.
# This is the tie correction that makes roc_auc agree with sklearn rather than breaking
# ties by input order.
function mean_ranks(x::AbstractVector{<:Real})
    n = length(x)
    p = sortperm(x)
    r = Vector{Float64}(undef, n)
    i = 1
    while i <= n
        j = i
        while j < n && x[p[j + 1]] == x[p[i]]
            j += 1
        end
        avg = (i + j) / 2
        for k in i:j
            r[p[k]] = avg
        end
        i = j + 1
    end
    return r
end

# One descending-threshold sweep, reused by both PR-based metrics. At each distinct
# score (high to low) it holds the cumulative TP/FP for "predict positive iff
# score >= threshold". Equal scores collapse to a single threshold — a classifier
# cannot separate them — which is what stops ties inflating either curve.
function _sweep(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer})
    p = sortperm(scores; rev = true)
    pos_total = count(==(1), labels)
    n = length(scores)
    rec = Float64[]; prec = Float64[]; thr = Float64[]
    tp = 0; fp = 0
    i = 1
    while i <= n
        j = i
        s = scores[p[i]]
        while j < n && scores[p[j + 1]] == s
            j += 1
        end
        for k in i:j
            labels[p[k]] == 1 ? (tp += 1) : (fp += 1)
        end
        push!(thr, s)
        push!(rec, pos_total == 0 ? 0.0 : tp / pos_total)
        push!(prec, tp / (tp + fp))
        i = j + 1
    end
    return (; rec, prec, thr)
end

"""
    average_precision(scores, labels) -> Float64

Average precision as the sklearn step-interpolated summary, AP = Σ (Rₙ − Rₙ₋₁)·Pₙ over
the descending-threshold sweep with R₀ = 0 — the area under the step PR curve, not a
trapezoidal interpolation between operating points (which would credit precision the
classifier never actually achieves). Returns NaN with no positives present.
"""
function average_precision(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer})
    count(==(1), labels) == 0 && return NaN
    s = _sweep(scores, labels)
    ap = 0.0
    prev_rec = 0.0
    @inbounds for k in eachindex(s.rec)
        ap += (s.rec[k] - prev_rec) * s.prec[k]
        prev_rec = s.rec[k]
    end
    return ap
end

"""
    precision_at_recall(scores, labels; floor=0.80) -> (; precision, recall, threshold)

The decision-rule operating point (PLAN): the highest precision among all thresholds
whose recall meets the floor. Returns that precision together with the recall and the
score threshold that achieve it, so the operating point is on record, not just the
number. Recall of 1.0 is always reachable (predict everything positive), so for any
floor <= 1 there is always an answer.
"""
function precision_at_recall(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer};
                             floor::Real = 0.80)
    count(==(1), labels) == 0 && return (; precision = NaN, recall = NaN, threshold = NaN)
    s = _sweep(scores, labels)
    best_p = -1.0; best_r = NaN; best_t = NaN
    @inbounds for k in eachindex(s.rec)
        if s.rec[k] >= floor && s.prec[k] > best_p
            best_p = s.prec[k]; best_r = s.rec[k]; best_t = s.thr[k]
        end
    end
    best_p < 0 && return (; precision = NaN, recall = NaN, threshold = NaN)
    return (; precision = best_p, recall = best_r, threshold = best_t)
end

"""
    confusion(scores, labels, threshold) -> (; tp, fp, tn, fn)

Counts for the rule "predict positive iff score >= threshold".
"""
function confusion(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer},
                   threshold::Real)
    tp = fp = tn = fn = 0
    @inbounds for i in eachindex(scores)
        pred = scores[i] >= threshold
        y = labels[i] == 1
        if pred && y
            tp += 1
        elseif pred && !y
            fp += 1
        elseif !pred && !y
            tn += 1
        else
            fn += 1
        end
    end
    return (; tp, fp, tn, fn)
end

function f1_at(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer}, threshold::Real)
    c = confusion(scores, labels, threshold)
    p = (c.tp + c.fp) == 0 ? 0.0 : c.tp / (c.tp + c.fp)
    r = (c.tp + c.fn) == 0 ? 0.0 : c.tp / (c.tp + c.fn)
    return (p + r) == 0 ? 0.0 : 2p * r / (p + r)
end
