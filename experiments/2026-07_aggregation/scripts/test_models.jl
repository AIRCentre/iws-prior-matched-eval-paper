# Contract + pre-registration test for the iteration-3 aggregation heads (AH1).
# CPU-only, no training: build each head net, check it honours train_cell's forward
# contract (256x256x1 -> (1, N) in [0, 1]), assert the heads are near-capacity-neutral
# against the promoted width net (m=2, 131,329), and JLD2 round-trip each new head type
# (GeMBlock, AttnPool, AttnPool2). The exact-count testset is frozen once measured (the
# iteration-2 pattern: the counts are the test's output, then pinned for pre-registration).
#
#   julia --project=experiments/2026-06_prior-aware-retrain/harness \
#         experiments/2026-07_aggregation/scripts/test_models.jl

using Test, Lux, LuxCore, NNlib, StableRNGs, Optimisers, JLD2, Zygote, LuxCUDA, CUDA

const SRC = normpath(joinpath(@__DIR__, "..", "..", "..", "src"))
const MODELS = normpath(joinpath(@__DIR__, "..", "models"))
include(joinpath(SRC, "model.jl"))          # SAR_CNN, ConvBlock, AggBlock, ClassifierBlock
include(joinpath(SRC, "serialize.jl"))      # serialize_model
include(joinpath(MODELS, "candidates.jl"))  # gem_net, attn_net, attn2_net + head layers

nparams(m) = length(first(Optimisers.destructure(Lux.setup(StableRNG(11), m)[1])))

const WIDTH = 131_329    # promoted width net (m=2), the iteration-3 baseline (D39/D42)

@testset "forward contract: 256x256x1 -> (1, N) in [0, 1]" begin
    x = zeros(Float32, 256, 256, 1, 2)
    for build in (gem_net, attn_net, attn2_net)
        m = build()
        ps, st = Lux.setup(StableRNG(11), m)
        yhat, _ = m(x, ps, LuxCore.testmode(st))
        @test size(yhat) == (1, 2)
        @test all(0f0 .<= yhat .<= 1f0)
    end
end

@testset "heads are near-capacity-neutral vs width (m=2)" begin
    g  = nparams(gem_net())
    a1 = nparams(attn_net())
    a2 = nparams(attn2_net())
    @test g  > WIDTH                  # each head adds only its own params over the backbone
    @test a1 > WIDTH
    @test a2 > WIDTH
    @test g < a1 < a2                 # GeM (1) < attn (~129) < 2-layer (~few thousand)
    @test a2 < WIDTH * 1.04           # heaviest head < ~4% over the backbone (D42 "~3%")
    @info "head param counts" width = WIDTH gem = g attn = a1 attn2 = a2 added_attn2 = a2 - WIDTH
end

@testset "head param counts: exact (frozen, AH1)" begin
    @test nparams(gem_net())   == 131_330
    @test nparams(attn_net())  == 131_458
    @test nparams(attn2_net()) == 135_490
end

@testset "heads serialise and reload (the new types)" begin
    for build in (gem_net, attn_net, attn2_net)
        m = build()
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
end

@testset "gem + warm-up on GPU (guards the scalar-index path, exercises the find warm-up)" begin
    if !CUDA.functional()
        @info "no functional GPU - skipping GPU backward / warm-up checks"
    else
        dev = gpu_device()
        @test warm_backbone_finds(dev, 32) === nothing
        # GeMBlock read its exponent as ps.p[1] - a disallowed scalar getindex on a CuArray
        # in the Zygote reverse. The broadcast fix must yield finite gradients on GPU.
        m = gem_net()
        ps, st = Lux.setup(StableRNG(11), m)
        ps = ps |> dev
        st = st |> dev
        x = rand(Float32, 256, 256, 1, 2) |> dev
        y = reshape(Float32[1, 0], 1, 2) |> dev
        gemloss(p) = sum(abs2, first(m(x, p, st)) .- y)
        g = only(Zygote.gradient(gemloss, ps))
        @test g !== nothing
        @test all(isfinite, Optimisers.destructure(g)[1])
    end
end
