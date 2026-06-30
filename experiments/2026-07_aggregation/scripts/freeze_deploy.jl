#!/usr/bin/env julia
# freeze_deploy.jl - freeze the gem deploy artefact before the lockbox read (iws-13 Phase 2,
# D45). The deploy bytes are the NORMALIZED artefact (results/deploy/model.jld2): the frozen
# experiment checkpoint with its dead StableRNGs Dropout rng swapped to a stdlib
# MersenneTwister so the platform loads it with no extra deps (scripts/normalize_deploy.jl).
# Records the deploy artefact's content sha256, the lab HEAD, the S3 backup URI, and a
# derived_from chain back to the experiment checkpoint (its own sha) and the normalizer, so
# the bytes that read against the lockbox and the bytes that deploy are provably one object
# with a traceable origin. Pin (seed, threshold) stays in deploy_pin.json. Recompute, never
# transcribe - both hashes are read off the committed files here. Value lands in
# results/deploy_freeze.json; D45 points here.
#
#   julia --project=<iter3 analysis> freeze_deploy.jl <s3_uri>

using SHA, JSON3, Dates

const HERE      = @__DIR__
const EXP3      = normpath(joinpath(HERE, ".."))
const ROOT      = normpath(joinpath(EXP3, "..", ".."))
const DEPLOY    = joinpath(EXP3, "results", "deploy", "model.jld2")
const SRC       = joinpath(EXP3, "results", "runs", "gem_seed23", "model.jld2")
const OUT       = joinpath(EXP3, "results", "deploy_freeze.json")
const RELDEPLOY = "experiments/2026-07_aggregation/results/deploy/model.jld2"
const RELSRC    = "experiments/2026-07_aggregation/results/runs/gem_seed23/model.jld2"
const RELPIN    = "experiments/2026-07_aggregation/results/deploy_pin.json"
const RELNORM   = "experiments/2026-07_aggregation/scripts/normalize_deploy.jl"

# sha256 of a file's bytes as lowercase hex - byte-for-byte the coreutils sha256sum value
file_sha256(path) = bytes2hex(sha256(read(path)))

function main()
    length(ARGS) == 1 || error("usage: freeze_deploy.jl <s3_uri>")
    s3_uri = ARGS[1]
    isfile(DEPLOY) || error("deploy artefact not found: $DEPLOY")
    isfile(SRC) || error("source checkpoint not found: $SRC")

    head = try readchomp(`git -C $ROOT rev-parse HEAD`) catch; "unknown" end

    out = (
        generated = Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        generator = "scripts/freeze_deploy.jl",
        model     = RELDEPLOY,
        pin       = RELPIN,
        lab_head  = head,
        sha256    = file_sha256(DEPLOY),
        s3_uri    = s3_uri,
        derived_from = (
            model         = RELSRC,
            sha256        = file_sha256(SRC),
            normalized_by = RELNORM,
            note          = "dead Dropout rng swapped StableRNGs.LehmerRNG -> MersenneTwister(23); forward provably unchanged under testmode",
        ),
    )
    open(OUT, "w") do io; JSON3.pretty(io, out) end
    println("deploy freeze:")
    println("  deploy sha256 ", out.sha256)
    println("  derived_from  ", out.derived_from.sha256, "  (", RELSRC, ")")
    println("  lab_head      ", head)
    println("  s3            ", s3_uri)
    println("wrote ", relpath(OUT, ROOT))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
