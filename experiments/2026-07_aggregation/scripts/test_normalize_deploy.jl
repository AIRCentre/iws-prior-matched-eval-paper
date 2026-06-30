# test_normalize_deploy.jl - the rng swap underneath the deploy normalization. A swap that
# silently moved a BN running stat, flipped a training flag, or dropped a sibling layer would
# corrupt the deploy artefact, so this pins swap_dropout_rng on a synthetic nested state:
# only the rng changes, every other field is identical (===), and a malformed state is
# rejected loud rather than written.

using Test, Random
include(joinpath(@__DIR__, "normalize_deploy.jl"))

@testset "swap_dropout_rng swaps only the rng" begin
    st = (
        layer_1 = (bn = (running_mean = [1.0f0, 2.0f0], running_var = [3.0f0, 4.0f0],
                         training = Val(true)),),
        layer_5 = (dense1 = (;),
                   dropout = (rng = MersenneTwister(99), training = Val(true)),
                   dense2 = (;)),
    )
    new = MersenneTwister(23)
    out = swap_dropout_rng(st, new)

    @test out.layer_5.dropout.rng === new
    @test out.layer_5.dropout.training === st.layer_5.dropout.training
    @test out.layer_5.dense1 === st.layer_5.dense1
    @test out.layer_5.dense2 === st.layer_5.dense2
    @test out.layer_1 === st.layer_1
    @test keys(out) == keys(st)
    @test keys(out.layer_5) == keys(st.layer_5)
    @test keys(out.layer_5.dropout) == keys(st.layer_5.dropout)
end

@testset "swap_dropout_rng rejects malformed state" begin
    @test_throws ErrorException swap_dropout_rng(
        (layer_5 = (dense1 = (;), dense2 = (;)),), MersenneTwister(1))
    @test_throws ErrorException swap_dropout_rng((foo = 1,), MersenneTwister(1))
end
