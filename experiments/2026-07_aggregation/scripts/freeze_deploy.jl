#!/usr/bin/env julia
# freeze_deploy.jl - freeze the gem deploy candidate's bytes before the lockbox read
# (iws-13 Phase 2, D45). Records the content sha256 of the pinned seed-23 checkpoint, the
# lab HEAD it was committed at, and the S3 backup URI, so the bytes read against the lockbox
# and the bytes that deploy are provably one object. The pin (seed, threshold) lives in
# deploy_pin.json; this carries only freeze provenance and points there. Recompute, never
# transcribe - the hash is read off the committed file here, so it cannot drift from a
# hand-copied value. Value lands in results/deploy_freeze.json; D45 points here.
#
#   julia --project=<iter3 analysis> freeze_deploy.jl <s3_uri>

using SHA, JSON3, Dates

const HERE     = @__DIR__
const EXP3     = normpath(joinpath(HERE, ".."))
const ROOT     = normpath(joinpath(EXP3, "..", ".."))
const MODEL    = joinpath(EXP3, "results", "runs", "gem_seed23", "model.jld2")
const OUT      = joinpath(EXP3, "results", "deploy_freeze.json")
const RELMODEL = "experiments/2026-07_aggregation/results/runs/gem_seed23/model.jld2"
const RELPIN   = "experiments/2026-07_aggregation/results/deploy_pin.json"

# sha256 of a file's bytes as lowercase hex - byte-for-byte the coreutils sha256sum value
file_sha256(path) = bytes2hex(sha256(read(path)))

function main()
    length(ARGS) == 1 || error("usage: freeze_deploy.jl <s3_uri>")
    s3_uri = ARGS[1]
    isfile(MODEL) || error("frozen model not found: $MODEL")

    digest = file_sha256(MODEL)
    head = try readchomp(`git -C $ROOT rev-parse HEAD`) catch; "unknown" end

    out = (
        generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        generator = "scripts/freeze_deploy.jl",
        model     = RELMODEL,
        pin       = RELPIN,
        lab_head  = head,
        sha256    = digest,
        s3_uri    = s3_uri,
    )
    open(OUT, "w") do io; JSON3.pretty(io, out) end
    println("freeze: sha256 ", digest)
    println("        lab_head ", head)
    println("        s3 ", s3_uri)
    println("wrote ", relpath(OUT, ROOT))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
