# Guards for the threshold-sweep figure (paper 2, Fig 1). The figure draws both operational
# models across the threshold and annotates the current model's 0.80 operating point, so the
# committed sweep CSV must carry the columns it plots, both model versions, and a 0.80 row for
# the current model whose rates are in range. Plain asserts - a failure exits nonzero, which is
# all a pre-render guard needs.

using CSV, DataFrames

const DATA_DIR = joinpath(@__DIR__, "data")

function sweep_csv()
    files = filter(f -> startswith(f, "sweep_both-models_") && endswith(f, ".csv"), readdir(DATA_DIR))
    length(files) == 1 || error("expected exactly one sweep_both-models_*.csv in $DATA_DIR, found $(length(files))")
    joinpath(DATA_DIR, only(files))
end

df = CSV.read(sweep_csv(), DataFrame; types = Dict("model_version" => String))

for c in ("model_version", "threshold", "precision", "recall", "f1", "fp")
    @assert c in names(df) "missing column $c"
end

const CURRENT = "20260602-01"
const RETIRED = "20260408T131223"
mvs = unique(df.model_version)
@assert CURRENT in mvs "current model $CURRENT absent from sweep"
@assert RETIRED in mvs "retired model $RETIRED absent from sweep"

cur80 = df[(df.model_version .== CURRENT) .& (abs.(df.threshold .- 0.80) .< 1e-6), :]
@assert nrow(cur80) == 1 "expected exactly one current-model row at threshold 0.80, got $(nrow(cur80))"
for col in (:precision, :recall, :f1)
    v = cur80[1, col]
    @assert 0.0 <= v <= 1.0 "current model $col at 0.80 out of range: $v"
end
@assert cur80[1, :fp] >= 0 "current model fp at 0.80 negative"

println("all checks passed: both models present, current 0.80 P/R/F1 = ",
        round(cur80[1, :precision]; digits = 3), "/", round(cur80[1, :recall]; digits = 3), "/",
        round(cur80[1, :f1]; digits = 3))
