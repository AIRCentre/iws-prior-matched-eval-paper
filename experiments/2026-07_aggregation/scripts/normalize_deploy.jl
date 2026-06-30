#!/usr/bin/env julia
# normalize_deploy.jl - produce the platform deploy artefact from the frozen gem experiment
# checkpoint (iws-13 Phase 2, D45). The aggregation harness seeded with StableRNGs, so the
# trained checkpoint's Dropout state carries a StableRNGs.LehmerRNG; the platform classifier
# has no StableRNGs dependency and the deployed 20260602-01 model carries a stdlib
# MersenneTwister. This swaps ONLY st.layer_5.dropout.rng (LehmerRNG -> MersenneTwister) and
# leaves model, ps, and every BatchNorm running statistic untouched. The rng is dead at
# inference - testmode disables Dropout, so it is never read - which makes the swap provably
# forward-neutral; that is asserted here, not assumed. Output is born under the platform's
# own JLD2, so deployment never leans on a cross-version read of these bytes.
#
# Requires an env matching the platform model-load stack PLUS StableRNGs to read the source:
#   JLD2 0.6.4, Lux 1.31.4, LuxCore 1.5.3, NNlib 0.9.34, StableRNGs 1.0.4, Statistics, Random
# (build per aux/build_gem_env.jl, then add StableRNGs). Value lands in results/deploy/;
# deploy_freeze.json re-points here with derived_from = the experiment checkpoint sha.
#
#   julia --project=<that env> normalize_deploy.jl

using JLD2, Random, StableRNGs, Lux, LuxCore, NNlib

const HERE        = @__DIR__
const EXP3        = normpath(joinpath(HERE, ".."))
const ROOT        = normpath(joinpath(EXP3, "..", ".."))
const SRC         = joinpath(EXP3, "results", "runs", "gem_seed23", "model.jld2")
const OUTDIR      = joinpath(EXP3, "results", "deploy")
const OUT         = joinpath(OUTDIR, "model.jld2")
const DEPLOY_SEED = 23   # gem's own seed; inert at inference (Dropout off) but honest

include(joinpath(ROOT, "src", "model.jl"))   # ConvBlock, ClassifierBlock, AggBlock, SAR_CNN; also using Statistics: mean

# GeMBlock, code byte-identical to experiments/2026-07_aggregation/models/candidates.jl (the
# definition the checkpoint was trained under). Inlined rather than include()d so this
# generator stays self-contained and clear of the candidates.jl training deps (Optimisers,
# Zygote); only the struct name and fields matter for JLD2 reconstruction.
struct GeMBlock <: LuxCore.AbstractLuxLayer
    eps::Float32
    init_p::Float32
end
GeMBlock(; eps = 1.0f-6, init_p = 3.0f0) = GeMBlock(eps, init_p)
LuxCore.initialparameters(::Random.AbstractRNG, g::GeMBlock) = (p = [g.init_p],)
LuxCore.initialstates(::Random.AbstractRNG, ::GeMBlock) = NamedTuple()
function (g::GeMBlock)(x, ps, st)
    xc = max.(x, g.eps)
    y = mean(xc .^ ps.p, dims = (1, 2)) .^ (1.0f0 ./ ps.p)
    y = reshape(y, size(y, 3), size(y, 4))
    return y, st
end

# swap only st.layer_5.dropout.rng; every other field (BN running stats, training flags, the
# sibling layers) is carried through identically. Guards the path so a wrong-shaped state
# fails loud rather than silently writing a corrupt artefact.
function swap_dropout_rng(st, new_rng)
    haskey(st, :layer_5) || error("st has no :layer_5")
    haskey(st.layer_5, :dropout) || error("st.layer_5 has no :dropout")
    haskey(st.layer_5.dropout, :rng) || error("st.layer_5.dropout has no :rng")
    dp2  = merge(st.layer_5.dropout, (rng = new_rng,))
    l5_2 = merge(st.layer_5, (dropout = dp2,))
    return merge(st, (layer_5 = l5_2,))
end

function main()
    isfile(SRC) || error("source checkpoint not found: $SRC")
    data = JLD2.load(SRC)
    for k in ("model", "ps", "st")
        haskey(data, k) || error("source checkpoint missing key: $k")
    end
    model, ps, st = data["model"], data["ps"], data["st"]

    st_norm = swap_dropout_rng(st, MersenneTwister(DEPLOY_SEED))

    # correctness gate: Dropout is off at inference, so the rng is unreachable and the
    # forward must be bit-identical before and after the swap
    x = rand(MersenneTwister(0), Float32, 256, 256, 1, 8)
    y_before = first(model(x, ps, LuxCore.testmode(st)))
    y_after  = first(model(x, ps, LuxCore.testmode(st_norm)))
    y_before == y_after || error("normalization changed the forward - rng is not inert")
    typeof(st_norm.layer_5.dropout.rng) == MersenneTwister || error("rng not swapped to MersenneTwister")
    st_norm.layer_5.dropout.training === st.layer_5.dropout.training || error("training flag perturbed")

    # carry every non-model/ps/st key through unchanged (training provenance from the source)
    extra = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in data if !(k in ("model", "ps", "st")))

    mkpath(OUTDIR)
    jldsave(OUT; model = model, ps = ps, st = st_norm, extra...)

    # reload under this same env and re-verify the forward
    d2 = JLD2.load(OUT)
    d2["st"].layer_5.dropout.rng isa MersenneTwister || error("reloaded rng wrong type")
    y_reload = first(d2["model"](x, d2["ps"], LuxCore.testmode(d2["st"])))
    y_reload == y_before || error("reloaded forward differs from source")

    println("wrote ", relpath(OUT, ROOT))
    println("  rng: StableRNGs.LehmerRNG -> ", typeof(st_norm.layer_5.dropout.rng), "(", DEPLOY_SEED, ")")
    println("  forward identical (source / normalized / reloaded): ", y_before == y_after == y_reload)
    println("  carried provenance keys: ", isempty(extra) ? "(none)" : sort(collect(keys(extra))))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
