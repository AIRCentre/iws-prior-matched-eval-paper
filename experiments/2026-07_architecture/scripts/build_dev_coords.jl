# build_dev_coords.jl — a committed dev-coords reference for the iteration-2 geography
# reads (the FP-core map, and the later FN/recall map). Joins the frozen dataset
# manifest's centre coordinates onto the dev split, sha-verifying the manifest against
# the pin so the reference is provably the pinned geometry, not a drifted copy.
# Re-runnable: given the pinned manifest it reproduces byte-for-byte.
#
#   julia --project=<iter2 analysis> build_dev_coords.jl [manifest.csv]
#   (default manifest path: /tmp/dataset_manifest_20260621T120557Z.csv)

using CSV, DataFrames, SHA

const PIN     = "20260621T120557Z"
const PIN_SHA = "8895bcd318c050eaf50d700d9ab33951f50fe109000d6b864aacb88fb866d829"
const HERE    = @__DIR__
const ITER    = normpath(joinpath(HERE, ".."))
const SPLIT   = normpath(joinpath(ITER, "..", "2026-06_prior-aware-retrain", "manifest",
                                  "split_manifest_$(PIN).csv"))
const OUT     = joinpath(ITER, "results", "dev_coords_$(PIN).csv")

function main(manifest_path)
    got = bytes2hex(SHA.sha256(read(manifest_path)))
    got == PIN_SHA || error("manifest sha $got != pin $PIN_SHA — not the pinned manifest")

    man = CSV.read(manifest_path, DataFrame; select = [:serial_id, :centre_lon, :centre_lat])
    spl = CSV.read(SPLIT, DataFrame; select = [:serial_id, :label, :split])
    dev = spl[spl.split .== "dev", :]

    j = innerjoin(dev, man, on = :serial_id)
    nrow(j) == nrow(dev) ||
        error("coord join dropped rows: $(nrow(dev)) dev, $(nrow(j)) matched")
    npos = count(==(1), j.label); nneg = count(==(0), j.label)
    (npos, nneg) == (865, 16435) ||
        error("dev composition $(npos)/$(nneg), expected 865/16435 (D24)")

    out = sort!(select(j, :serial_id, :label, :centre_lon, :centre_lat), :serial_id)
    mkpath(dirname(OUT))
    CSV.write(OUT, out)
    println("dev coords: $(nrow(out)) rows ($npos pos / $nneg neg); manifest sha OK; -> $OUT")
end

main(get(ARGS, 1, "/tmp/dataset_manifest_$(PIN).csv"))
