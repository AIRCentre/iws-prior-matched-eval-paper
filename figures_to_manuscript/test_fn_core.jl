# Guards for the migrated fn_core figure (paper 2, Fig 3). The figure is plot-only, so
# these check that what it draws is internally consistent with the committed fn_core.json
# it reads — the histogram it bars, the two annotated counts, and the band overlay's
# forgone = systematic + stochastic identity. Plain asserts: a failure throws and exits
# nonzero, which is all a pre-render guard needs. The cross-family computation has its own
# test in the experiment (scripts/test_fn_core.jl); this does not re-check that.

using JSON3

const REL = joinpath("experiments", "2026-07_aggregation", "results", "fn_core.json")

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, REL)) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

d = JSON3.read(read(joinpath(find_repo_root(), REL), String))

mh    = d.gem_miss_hist
ghist = [mh.missed_in_0, mh.missed_in_1, mh.missed_in_2, mh.missed_in_3, mh.missed_in_4, mh.missed_in_5]
@assert sum(ghist) == d.npos == 865 "miss histogram sums to $(sum(ghist)), expected npos $(d.npos)"

# the two panel-(a) annotations must be the counts they claim
@assert d.gem_persistent.n == mh.missed_in_5 "gem 5/5 annotation $(mh.missed_in_5) != gem_persistent.n $(d.gem_persistent.n)"
@assert d.fn_core.n <= d.gem_persistent.n "core $(d.fn_core.n) exceeds gem-persistent $(d.gem_persistent.n)"

band = d.band_deploy_seed
@assert length(band) == 4 "band has $(length(band)) rows, expected 4"
@assert all(isapprox.([r.recall for r in band], [0.70, 0.75, 0.80, 0.85]; atol = 1e-9)) "band recalls $([r.recall for r in band])"

for r in band
    @assert r.stochastic_core == r.forgone - r.systematic_core "recall $(r.recall): stochastic $(r.stochastic_core) != forgone $(r.forgone) - systematic $(r.systematic_core)"
    @assert r.systematic_core <= min(r.forgone, d.fn_core.n) "recall $(r.recall): systematic_core $(r.systematic_core) exceeds min(forgone, core)"
end

forg = [r.forgone for r in band]
@assert issorted(forg; rev = true) "forgone not non-increasing across the band: $forg"

println("all checks passed: histogram sums to $(d.npos), gem 5/5 $(d.gem_persistent.n), core $(d.fn_core.n), band forgone $forg")
