# Contract + pre-registration test for the iteration-2 candidate architectures
# (A4). CPU-only, no training: build each net, check it honours train_cell's
# forward contract (256x256x1 -> (1, N) in [0, 1]), and assert the param-count
# relationships the ladder rests on - the two directed rungs identical to the
# anchor, the width rung a real but bounded increase. A JLD2 round-trip on
# dilated_net confirms the one new type (DilConvBlock) serialises and reloads.
#
#   julia --project=experiments/2026-06_prior-aware-retrain/harness \
#         experiments/2026-07_architecture/scripts/test_models.jl

using Test, Lux, LuxCore, NNlib, StableRNGs, Optimisers, JLD2

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
const MODELS = normpath(joinpath(@__DIR__, "..", "models"))
include(joinpath(SRC, "model.jl"))          # SAR_CNN, ConvBlock, AggBlock, ClassifierBlock
include(joinpath(SRC, "serialize.jl"))      # serialize_model
include(joinpath(MODELS, "candidates.jl"))  # width_net, stride1_net, dilated_net

nparams(m) = length(first(Optimisers.destructure(Lux.setup(StableRNG(11), m)[1])))

const ANCHOR = nparams(SAR_CNN())

@testset "forward contract: 256x256x1 -> (1, N) in [0, 1]" begin
    x = zeros(Float32, 256, 256, 1, 2)
    for build in (SAR_CNN, width_net, stride1_net, dilated_net)
        m = build()
        ps, st = Lux.setup(StableRNG(11), m)
        yhat, _ = m(x, ps, LuxCore.testmode(st))
        @test size(yhat) == (1, 2)
        @test all(0f0 .<= yhat .<= 1f0)
    end
end

@testset "directed rungs are parameter-neutral" begin
    @test nparams(stride1_net()) == ANCHOR
    @test nparams(dilated_net()) == ANCHOR
end

@testset "width is a real, bounded capacity increase" begin
    w = nparams(width_net())
    @test w > ANCHOR
    @test w < 283_329                # the draft net (D25); stay well short, PLAN #3
    @info "param counts" anchor = ANCHOR width = w
end

@testset "capacity rungs: exact counts, monotone, past draft scale" begin
    w2 = nparams(width_net())
    w3 = nparams(width3_net())
    w4 = nparams(width4_net())
    @test w3 == 290_657             # m=3, just past the draft net (283_329), on the width axis (D41)
    @test w4 == 512_449             # m=4
    @test ANCHOR < w2 < w3 < w4
    @info "capacity ladder params" anchor = ANCHOR m2 = w2 m3 = w3 m4 = w4
end

@testset "dilated_net serialises and reloads (the new type)" begin
    m = dilated_net()
    ps, st = Lux.setup(StableRNG(11), m)
    bytes = serialize_model(m, ps, st,
                            (train_loss = 0f0, val_loss = NaN32, epochs_run = 0), "test")
    path, io = mktemp()
    write(io, bytes)
    close(io)
    loaded = JLD2.load(path)
    @test typeof(loaded["model"]) == typeof(m)
    theta1, _ = Optimisers.destructure(ps)
    theta2, _ = Optimisers.destructure(loaded["ps"])
    @test theta1 == theta2
    rm(path; force = true)
end
