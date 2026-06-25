# Gating test for phase0_sets.jl. Stdlib only — synthetic cases with known answers,
# obvious / boundary / failure. Run under any Julia; no analysis deps needed.

include(joinpath(@__DIR__, "phase0_sets.jl"))

passed = 0
function check(cond, msg)
    cond || error("FAIL: $msg")
    global passed += 1
end

# --- error_sets: a small hand-worked case -------------------------------------------
# serial 1 (pos, 0.90) -> tp; 2 (neg, 0.40) -> tn; 3 (neg, 0.60) -> fp; 4 (pos, 0.10) -> fn
let
    s = error_sets([1, 2, 3, 4], [0.90, 0.40, 0.60, 0.10], [1, 0, 0, 1], 0.5)
    check(s.fp == Set([3]), "fp set")
    check(s.fn == Set([4]), "fn set")
    check(s.tp == 1, "tp count")
    check(s.tn == 1, "tn count")
    check(s.n_fp == 1 && s.n_fn == 1, "counts agree with sets")
end

# boundary: score == threshold predicts positive (>=), so a negative there is a fp
let
    s = error_sets([7], [0.5], [0], 0.5)
    check(s.fp == Set([7]) && s.tn == 0, "threshold is inclusive (>=)")
end
# and a positive exactly at threshold is a tp, not a fn
let
    s = error_sets([8], [0.5], [1], 0.5)
    check(s.tp == 1 && isempty(s.fn), "positive at threshold is tp")
end

# all-correct -> empty error sets
let
    s = error_sets([1, 2], [0.9, 0.1], [1, 0], 0.5)
    check(isempty(s.fp) && isempty(s.fn), "no errors when separable")
end

# mismatched lengths throw
check(try error_sets([1], [0.5, 0.6], [0], 0.5); false catch; true end, "length mismatch throws")

# --- jaccard ------------------------------------------------------------------------
check(jaccard(Set([1, 2, 3]), Set([2, 3, 4])) == 0.5, "jaccard overlap")
check(jaccard(Set{Int}(), Set{Int}()) == 1.0, "empty-empty jaccard is 1")
check(jaccard(Set([1, 2]), Set([3, 4])) == 0.0, "disjoint jaccard is 0")
check(jaccard(Set([1, 2]), Set([1, 2])) == 1.0, "identical jaccard is 1")

# --- core ---------------------------------------------------------------------------
check(core([Set([1, 2, 3]), Set([2, 3, 4]), Set([2, 5])]) == Set([2]), "core intersection")
check(core(Vector{Set{Int}}()) == Set{Int}(), "empty core")
check(core([Set([1, 2])]) == Set([1, 2]), "single-set core is itself")

# --- fixed_by -----------------------------------------------------------------------
check(fixed_by(Set([1, 2, 3]), [Set([3, 4])]) == Set([1, 2]), "fixed_by removes overlap")
check(fixed_by(Set([1, 2]), Vector{Set{Int}}()) == Set([1, 2]), "fixed_by with no others is identity")
check(fixed_by(Set([1, 2]), [Set([1]), Set([2])]) == Set{Int}(), "fixed_by across several others")

# --- mean_pairwise_jaccard ----------------------------------------------------------
check(mean_pairwise_jaccard([Set([1, 2]), Set([1, 2]), Set([1, 2])]) == 1.0, "identical sets fully stable")
check(mean_pairwise_jaccard([Set([1, 2]), Set([3, 4])]) == 0.0, "disjoint sets unstable")
check(mean_pairwise_jaccard([Set([1, 2])]) == 1.0, "single set trivially stable")

println("phase0_sets: $passed assertions passed")
