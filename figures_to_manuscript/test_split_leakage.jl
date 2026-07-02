# Guards for the split-leakage figure (paper 2, Fig 2). The map panel colours the
# positives by split, so the join that assigns each positive its split must be clean
# and the per-split counts must be exactly the frozen sizing basis — otherwise the
# figure would misreport the split it is meant to illustrate. Plain asserts: an
# @assert throws and exits nonzero, which is all a pre-render guard needs.

using CSV, DataFrames, JSON3

const ASOF = "20260621T120557Z"

function find_repo_root()
    d = @__DIR__
    for _ in 1:6
        isfile(joinpath(d, "experiments", "2026-06_prior-aware-retrain", "manifest",
                        "split_manifest_$(ASOF).csv")) && return d
        d = dirname(d)
    end
    error("repo root not found from $(@__DIR__)")
end

const ITER1 = joinpath(find_repo_root(), "experiments", "2026-06_prior-aware-retrain")

pos   = CSV.read(joinpath(ITER1, "results", "positives_hotspot_id_$(ASOF).csv"), DataFrame)
man   = CSV.read(joinpath(ITER1, "manifest", "split_manifest_$(ASOF).csv"), DataFrame)
basis = JSON3.read(read(joinpath(ITER1, "results", "split_sizing_basis_$(ASOF).json"), String))

@assert nrow(pos) == 6868 "positives table: expected 6868, got $(nrow(pos))"

posm = man[man.label .== 1, [:serial_id, :split]]
@assert nrow(posm) == 6868 "split-manifest positives: expected 6868, got $(nrow(posm))"

j = leftjoin(pos, posm, on = :serial_id)
@assert nrow(j) == 6868 "join changed row count: $(nrow(j))"
@assert !any(ismissing, j.split) "some positives resolved no split"

@assert all(-180 .<= j.centre_lon .<= 180) "longitude out of range"
@assert all(-90 .<= j.centre_lat .<= 90) "latitude out of range"

n = Dict(String(r.split) => r.n for r in eachrow(combine(groupby(j, :split), nrow => :n)))
@assert n["train"]   == basis.train.pos   "train count $(n["train"]) != basis $(basis.train.pos)"
@assert n["dev"]     == basis.dev.pos     "dev count $(n["dev"]) != basis $(basis.dev.pos)"
@assert n["lockbox"] == basis.lockbox.pos "lockbox count $(n["lockbox"]) != basis $(basis.lockbox.pos)"
@assert basis.train.pos + basis.dev.pos + basis.lockbox.pos == basis.totals.pos == 6868 "split totals do not sum to 6868"

println("all checks passed: 6868 positives, splits $(n["train"])/$(n["dev"])/$(n["lockbox"]) (train/dev/lockbox)")
