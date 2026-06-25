# calibrate.jl - post-hoc prior correction and calibration-quality metrics (S8, iws-1).
#
# S9 read the over-firing as a score-shift, not a curve property (D31): a balanced-trained
# net applied to the ~5% stream emits posteriors that still assume a 1:1 prior, so they read
# far too confident. Saerens' adjustment re-weights those posteriors to a target prior
# (saerens2002). It is strictly monotone in the score, so it leaves every rank-based number
# - ROC-AUC, average precision, precision@recall - untouched; what it moves is the
# probabilities themselves. That is the whole of Arm B: honest probabilities for the D07
# axis, and the H1 refutation restated as a recoverable shift rather than a discrimination gap.
#
# Stdlib-only (Statistics) so it loads under both the contract harness and the analysis env,
# and so iteration-2's lockbox read can reuse it on the promoted model.

using Statistics: mean

"""
    saerens_adjust(scores, π_src, π_tgt) -> Vector{Float64}

Saerens closed-form prior correction. For a source posterior p = P(y=1|x) calibrated at the
training prior π_src, return the posterior at π_tgt:

    p' = a·p / (a·p + b·(1−p)),   a = π_tgt/π_src,   b = (1−π_tgt)/(1−π_src).

Parameter-free: nothing is fitted, so no calibration split is consumed and no metric computed
on the corrected scores carries in-sample optimism. Strictly increasing in p for priors in
(0,1), hence rank-preserving - which is why it cannot move precision@recall.
"""
function saerens_adjust(scores::AbstractVector{<:Real}, π_src::Real, π_tgt::Real)
    (0 < π_src < 1) || error("π_src must be in (0,1), got $π_src")
    (0 < π_tgt < 1) || error("π_tgt must be in (0,1), got $π_tgt")
    a = π_tgt / π_src
    b = (1 - π_tgt) / (1 - π_src)
    return [a * p / (a * p + b * (1 - p)) for p in scores]
end

"""
    saerens_em(scores, π_src; init, maxiter, tol) -> (; prior, iters, converged)

Saerens EM estimate of the target prior from UNLABELLED scores (saerens2002, §2.2): holding
the source posteriors fixed, alternate adjusting to the current prior estimate and
re-averaging until it settles. Recovers the operational prior without touching labels - a
corroboration that the data agrees with the ~5% we score at, not a fitted input to the
headline. The estimate is clamped off 0 and 1 so the adjustment stays well defined.
"""
function saerens_em(scores::AbstractVector{<:Real}, π_src::Real;
                    init::Real = mean(scores), maxiter::Int = 1000, tol::Real = 1e-10)
    phat = clamp(float(init), 1e-12, 1 - 1e-12)
    iters = 0
    converged = false
    for it in 1:maxiter
        iters = it
        q = saerens_adjust(scores, π_src, phat)
        pnew = clamp(mean(q), 1e-12, 1 - 1e-12)
        if abs(pnew - phat) < tol
            phat = pnew
            converged = true
            break
        end
        phat = pnew
    end
    return (prior = phat, iters = iters, converged = converged)
end

"""
    brier(scores, labels) -> Float64

Mean squared error of the probability against the 0/1 label. Lower is better; 0 is perfect.
"""
brier(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer}) =
    mean((float.(scores) .- float.(labels)) .^ 2)

"""
    nll(scores, labels; ϵ=1e-12) -> Float64

Mean negative log-likelihood (log loss), clamped off 0 and 1 so it stays finite under any score.
"""
function nll(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer}; ϵ::Float64 = 1e-12)
    p = clamp.(float.(scores), ϵ, 1 - ϵ)
    y = float.(labels)
    return mean(@. -(y * log(p) + (1 - y) * log(1 - p)))
end

"""
    reliability_bins(scores, labels; nbins=10) -> (; conf, freq, count)

Reliability table by equal-count (quantile) bins - robust under heavy imbalance, where
equal-width bins leave the high-score bins all but empty. Splits the score-sorted scenes into
nbins contiguous groups and returns, per group, the mean predicted probability (confidence),
the empirical positive rate, and the group size.
"""
function reliability_bins(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer};
                          nbins::Int = 10)
    n = length(scores)
    n == length(labels) || throw(DimensionMismatch("scores and labels differ in length"))
    nbins <= n || error("nbins=$nbins exceeds the $n scenes")
    p = sortperm(scores)
    conf = Float64[]; freq = Float64[]; cnt = Int[]
    lo = 1
    for b in 1:nbins
        hi = round(Int, b * n / nbins)
        hi < lo && continue
        idx = p[lo:hi]
        push!(conf, mean(scores[idx]))
        push!(freq, mean(labels[idx]))
        push!(cnt, length(idx))
        lo = hi + 1
    end
    return (conf = conf, freq = freq, count = cnt)
end

"""
    ece(scores, labels; nbins=10) -> Float64

Expected calibration error: the count-weighted mean gap between confidence and empirical rate
across the equal-count reliability bins.
"""
function ece(scores::AbstractVector{<:Real}, labels::AbstractVector{<:Integer}; nbins::Int = 10)
    rb = reliability_bins(scores, labels; nbins = nbins)
    n = sum(rb.count)
    return sum(rb.count[i] / n * abs(rb.conf[i] - rb.freq[i]) for i in eachindex(rb.count))
end
