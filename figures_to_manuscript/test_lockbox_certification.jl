# Ties Fig 5 back to the artefacts: recomputes AUC and the fixed-threshold operating
# point from the committed per-scene scores and asserts they reproduce the numbers in
# lockbox_read.json and fresh_holdout_read.json (the same numbers the figure annotates).
# If the scores or the reads drift apart, this fails before a figure is drawn.

using CSV, DataFrames, JSON3, Statistics

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, "experiments", "2026-07_aggregation", "results",
                        "lockbox", "lockbox_read.json")) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

const REPO  = find_repo_root()
const AGG   = joinpath(REPO, "experiments", "2026-07_aggregation", "results")
const PRIOR = 0.05

prec_at_prior(tpr, fpr, pri) =
    (d = tpr * pri + fpr * (1 - pri); d == 0 ? 1.0 : tpr * pri / d)

function roc_auc(scores, labels)
    idx = sortperm(scores; rev = true)
    s = scores[idx]; y = labels[idx]
    nP = count(==(1), y); nN = length(y) - nP
    tp = 0; fp = 0; pf = 0.0; pt = 0.0; auc = 0.0; i = 1; n = length(y)
    while i <= n
        j = i
        while j <= n && s[j] == s[i]
            y[j] == 1 ? (tp += 1) : (fp += 1)
            j += 1
        end
        tpr = tp / nP; fpr = fp / nN
        auc += (fpr - pf) * (tpr + pt) / 2
        pf = fpr; pt = tpr; i = j
    end
    auc
end

function op_point(scores, labels, thr)
    keep = scores .>= thr
    nP = count(==(1), labels); nN = length(labels) - nP
    tp = count(labels[keep] .== 1); fp = count(keep) - tp
    tpr = tp / nP; fpr = fp / nN
    (tp = tp, fp = fp, recall = tpr, precision = prec_at_prior(tpr, fpr, PRIOR), fpr = fpr)
end

passed = 0
check(cond, msg) = (@assert cond msg; global passed += 1)

lb  = CSV.read(joinpath(AGG, "lockbox", "scores_lockbox.csv"), DataFrame)
fr  = CSV.read(joinpath(AGG, "fresh_holdout", "scores_fresh.csv"), DataFrame)
lbj = JSON3.read(read(joinpath(AGG, "lockbox", "lockbox_read.json"), String))
frj = JSON3.read(read(joinpath(AGG, "fresh_holdout", "fresh_holdout_read.json"), String))

check(nrow(lb) == lbj.n && count(==(1), lb.label) == lbj.n_pos, "lockbox counts != read")
check(nrow(fr) == frj.full.n && count(==(1), fr.label) == frj.full.n_pos, "fresh counts != read")

check(isapprox(roc_auc(Float64.(lb.score), Int.(lb.label)), lbj.auc; atol = 1e-3),
      "lockbox AUC != read")
check(isapprox(roc_auc(Float64.(fr.score), Int.(fr.label)), frj.full.auc; atol = 1e-3),
      "fresh AUC != read")

thr = lbj.dev_fixed_threshold
lo  = op_point(Float64.(lb.score), Int.(lb.label), thr)
check(lo.tp == lbj.at_dev_threshold.tp && lo.fp == lbj.at_dev_threshold.fp,
      "lockbox confusion at θ != read")
check(isapprox(lo.recall, lbj.at_dev_threshold.recall; atol = 1e-3) &&
      isapprox(lo.precision, lbj.at_dev_threshold.precision; atol = 1e-3),
      "lockbox operating point != read")

fo = op_point(Float64.(fr.score), Int.(fr.label), thr)
check(isapprox(fo.recall, frj.full.operational_at_prior.recall; atol = 1e-3) &&
      isapprox(fo.precision, frj.full.operational_at_prior.precision; atol = 1e-3),
      "fresh operating point != read")
check(isapprox(fo.fpr, frj.full.fpr; atol = 1e-3), "fresh FPR != read")

# the certification claim the figure rests on: discrimination holds, the fixed point decays
check(frj.full.auc > 0.98, "fresh AUC unexpectedly low")
check(lo.precision - fo.precision > 0.08, "expected a material out-of-time precision drop")

println("all $passed assertions passed")
