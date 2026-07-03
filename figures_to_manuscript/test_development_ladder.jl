# Checks the committed artefacts Fig 4 reads, and the claims the figure makes about
# them: the factorial cell means resolve, cell D is the promoted data cell and is the
# carried-forward anchor, every band model has its five seeds at the 0.80 floor, the
# contrast tables mark width and gem as promoted, and the spine climbs monotonically.
# If any source table drifts, this fails before a figure is drawn.

using CSV, DataFrames, Statistics

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, "experiments", "2026-06_prior-aware-retrain",
                        "results", "factorial_cellmeans.csv")) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

const REPO  = find_repo_root()
const ITER1 = joinpath(REPO, "experiments", "2026-06_prior-aware-retrain", "results")
const ITER2 = joinpath(REPO, "experiments", "2026-07_architecture", "results")
const ITER3 = joinpath(REPO, "experiments", "2026-07_aggregation", "results")
const FLOOR = 0.8

band_prec(df, model) =
    df[(df.model .== model) .& isapprox.(df.recall_floor, FLOOR; atol = 1e-6), :precision]

passed = 0
check(cond, msg) = (@assert cond msg; global passed += 1)

cm = CSV.read(joinpath(ITER1, "factorial_cellmeans.csv"), DataFrame)
p  = cm[cm.metric .== "op_precision", :]
cellp = Dict(r.cell => r.mean for r in eachrow(p))
check(issetequal(keys(cellp), ["A", "C", "D", "E"]), "factorial op_precision cells not {A,C,D,E}")
check(argmax(cellp) == "D", "cell D is not the top-precision factorial cell")
for c in ("A", "C", "D", "E")
    row = p[p.cell .== c, :]
    check(row.lo[1] <= row.mean[1] <= row.hi[1], "cell $c CI does not bracket its mean")
end

lad  = CSV.read(joinpath(ITER2, "ladder_band.csv"), DataFrame)
cap  = CSV.read(joinpath(ITER2, "capacity_band.csv"), DataFrame)
head = CSV.read(joinpath(ITER3, "head_ladder_band.csv"), DataFrame)

for (df, model) in [(lad, "anchor"), (lad, "width"), (lad, "dilated"), (lad, "stride1"),
                    (cap, "width3"), (cap, "width4"),
                    (head, "gem"), (head, "attn"), (head, "attn2"), (head, "width")]
    check(length(band_prec(df, model)) == 5, "$model has != 5 seeds at floor $FLOOR")
end

# the data-stage spine point is the factorial anchor carried into iteration 2
anchor = mean(band_prec(lad, "anchor"))
check(isapprox(anchor, cellp["D"]; atol = 1e-3), "iteration-2 anchor != factorial cell D")

lc = CSV.read(joinpath(ITER2, "ladder_contrasts.csv"), DataFrame)
hc = CSV.read(joinpath(ITER3, "head_ladder_contrasts.csv"), DataFrame)
check(lc[lc.rung .== "width", :verdict][1] == "promote", "width not marked promote")
check(hc[hc.rung .== "gem", :verdict][1] == "promote", "gem not marked promote")

d_data = cellp["D"]
d_cap  = mean(band_prec(lad, "width"))
d_agg  = mean(band_prec(head, "gem"))
check(d_data < d_cap < d_agg, "spine is not monotone increasing")
check(isapprox(d_cap, 0.868; atol = 0.005), "width mean off expected ~0.868")
check(isapprox(d_agg, 0.924; atol = 0.005), "gem mean off expected ~0.924")

println("all $passed assertions passed")
