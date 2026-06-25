# phase0_sets.jl — set-algebra primitive for the Phase-0 re-read. Pure functions over
# (serial, score, label) and over id-sets: no IO and no packages, so the test loads
# nothing heavy and the driver owns all the CSV/plot machinery. The error sets are the
# unit everything else is built from — the irreducible core, the variety-attributable
# difference, the ratio-pair overlap and the seed-stability Jaccards.

# Predict positive iff score >= threshold, matching metrics.jl `confusion` exactly, and
# split the scene serials into the false-positive and false-negative id-sets at that
# operating point. tp/tn come back as counts (we never need their id-sets here).
function error_sets(serials::AbstractVector{<:Integer}, scores::AbstractVector{<:Real},
                    labels::AbstractVector{<:Integer}, threshold::Real)
    length(serials) == length(scores) == length(labels) ||
        throw(DimensionMismatch("serials, scores, labels differ in length"))
    fp = Set{Int}(); fn = Set{Int}()
    tp = 0; tn = 0
    @inbounds for i in eachindex(serials)
        pred = scores[i] >= threshold
        if labels[i] == 1
            pred ? (tp += 1) : push!(fn, Int(serials[i]))
        else
            pred ? push!(fp, Int(serials[i])) : (tn += 1)
        end
    end
    return (; fp, fn, tp, tn, n_fp = length(fp), n_fn = length(fn))
end

# Two empty sets are identical, so Jaccard 1.0 — the degenerate but correct limit, and
# the convention the seed-stability read needs (a cell that never errs is perfectly
# stable, not undefined).
jaccard(a::AbstractSet, b::AbstractSet) =
    (isempty(a) && isempty(b)) ? 1.0 : length(intersect(a, b)) / length(union(a, b))

# The irreducible core: scenes every set gets wrong. Empty collection -> empty core.
core(sets::AbstractVector{<:AbstractSet}) =
    isempty(sets) ? Set{Int}() : reduce(intersect, sets)

# Scenes in `a` but not in any of `others` — e.g. narrow-cell false positives that the
# wide cell no longer makes (the variety-attributable set), at a matched seed.
fixed_by(a::AbstractSet, others::AbstractVector{<:AbstractSet}) =
    isempty(others) ? copy(a) : setdiff(a, reduce(union, others))

# Mean pairwise Jaccard across a cell's per-seed error sets — the seed-stability read.
# A single set (or none) is trivially stable.
function mean_pairwise_jaccard(sets::AbstractVector{<:AbstractSet})
    n = length(sets)
    n < 2 && return 1.0
    tot = 0.0; c = 0
    for i in 1:(n - 1), j in (i + 1):n
        tot += jaccard(sets[i], sets[j]); c += 1
    end
    return tot / c
end
