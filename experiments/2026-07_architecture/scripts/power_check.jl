# power_check.jl — can the frozen dev set resolve the precision gaps the
# architecture ladder needs to see, or is the search underpowered before it
# starts? Reads iteration-1's committed seed-paired contrasts and cell means and
# emits the resolvable gap plus the promotion margin. Stdlib only, so it runs
# under any Julia on the box without an analysis env.
#
# Why the paired SE is the right handle. Every seed of every cell is scored on the
# SAME frozen dev split, and the comparisons are seed-paired (a seed fixes the data
# path via StableRNG), so the finite-dev draw is a common term that cancels in the
# pairing. What limits a model-vs-model comparison is therefore training
# stochasticity, not test-set sampling. The variety D-A contrast gives a real
# measured paired SE on this exact split — the best proxy we have for an
# architecture-vs-D paired comparison.

using Printf, Dates

const HERE  = @__DIR__
const ITER1 = normpath(joinpath(HERE, "..", "..", "2026-06_prior-aware-retrain", "results"))
const OUT   = normpath(joinpath(HERE, "..", "results", "power_check.md"))
const PIN   = "20260621T120557Z"

# Two-sided 95% and one-sided 80%-power t quantiles at df = 4 (five seeds, D26).
# Hard-coded with provenance rather than pulling in Distributions for two table
# look-ups; the seed count is fixed at 5, so df never moves.
const T_CRIT_95_DF4 = 2.7764   # quantile(TDist(4), 0.975)
const T_POW_80_DF4  = 0.9410   # quantile(TDist(4), 0.80)

# One numeric field from a labelled CSV, matched on the first column (contrast or
# cell) and the metric column. Both factorial_*.csv carry `metric` in column 2.
function field(path::AbstractString, key1::AbstractString, metric::AbstractString,
               col::AbstractString)
    lines  = readlines(path)
    header = split(strip(lines[1]), ',')
    ci = findfirst(==(col), header)
    ci === nothing && error("column '$col' not in $path")
    for ln in @view lines[2:end]
        isempty(strip(ln)) && continue
        f = split(strip(ln), ',')
        f[1] == key1 && f[2] == metric && return parse(Float64, f[ci])
    end
    error("row ($key1, $metric) not in $path")
end

function main()
    contrasts = joinpath(ITER1, "factorial_contrasts.csv")
    cellmeans = joinpath(ITER1, "factorial_cellmeans.csv")
    for p in (contrasts, cellmeans)
        isfile(p) || error("missing iteration-1 artefact: $p")
    end

    se = field(contrasts, "variety D-A (balanced)", "op_precision", "se")

    detect = T_CRIT_95_DF4 * se                  # 95% paired CI excludes zero
    mdd80  = (T_CRIT_95_DF4 + T_POW_80_DF4) * se  # 80% power to detect
    margin = detect                               # promotion bar: beat anchor by > paired 95% CI

    # self-checks: synthetic exact, then a sanity band on the real figure
    @assert isapprox(T_CRIT_95_DF4 * 0.01, 0.027764; atol = 1e-6)
    @assert 0.018 < detect < 0.025 "detection threshold outside expected band: $detect"

    d_mean = field(cellmeans, "D", "op_precision", "mean")
    d_lo   = field(cellmeans, "D", "op_precision", "lo")
    d_hi   = field(cellmeans, "D", "op_precision", "hi")

    gen = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
    open(OUT, "w") do io
        println(io, "# Power check — iteration-2 architecture ladder\n")
        println(io, "Generated $gen · source `factorial_contrasts.csv`, ",
                    "`factorial_cellmeans.csv` (iteration-1, pin $PIN) · stdlib only.\n")
        println(io, "Comparison runs on the frozen dev split, seed-paired, so the limiting ",
                    "noise is training stochasticity, not the finite-dev draw.\n")
        @printf(io, "- Paired SE (variety D-A, op precision\\@r0.80): **%.5f**\n", se)
        @printf(io, "- Resolvable gap, bare significance (paired 95%% CI excludes 0): **%.4f** (%.1f pts)\n",
                detect, 100 * detect)
        @printf(io, "- Resolvable gap, 80%% power: **%.4f** (%.1f pts)\n", mdd80, 100 * mdd80)
        @printf(io, "- Promotion margin (beat anchor by more than this): **%.4f**\n", margin)
        @printf(io, "- Anchor (cell D) op precision\\@r0.80: **%.4f** [%.4f, %.4f] (across-seed)\n",
                d_mean, d_lo, d_hi)
        println(io, "\nRead: the ladder resolves ~2-3 precision-point gaps against a ",
                    ">=7-point climb to the 0.90 bar — adequately powered. Candidates within ",
                    "~2 pts of each other are ties at five seeds; escalate the shortlist to ",
                    "more seeds or pick on a secondary axis. The across-seed absolute CI above ",
                    "governs reporting the headline, not ranking models.")
    end

    @printf("paired SE                 %.5f\n", se)
    @printf("resolvable gap (sig)      %.4f  (%.1f pts)\n", detect, 100 * detect)
    @printf("resolvable gap (80%% pwr)  %.4f  (%.1f pts)\n", mdd80, 100 * mdd80)
    @printf("promotion margin          %.4f\n", margin)
    @printf("anchor D op P\\@r0.80       %.4f [%.4f, %.4f]\n", d_mean, d_lo, d_hi)
    println("wrote $OUT")
end

main()
