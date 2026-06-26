# Iteration-2 candidate architectures (A4, pre-registered). Three zero-arg
# constructors that drop into train_cell's model_fn path (A3); the anchor is
# SAR_CNN itself (src/model.jl) and is not repeated here.
#
# width_net   - uniform 2x channels (1->32->64->128), the capacity probe: does a
#               larger pooled representation alone move precision@recall-0.80? The
#               only param-adding rung, kept well short of the draft net's 283k so
#               capacity stays matched to the 4,466-positive budget (PLAN #3).
# stride1_net - block-1 stride 2->1, keeping the early wave-packet texture the
#               deployed stride-2 7x7 conv throws away. Parameter-identical to the
#               anchor (the global-average head absorbs the larger feature map), so
#               a win reads as a resolution effect, not capacity. Heavy at train
#               time - checkpointed at A5 if it will not fit the L4 at batch 32.
# dilated_net - block-2/3 dilated x2 for receptive field at unchanged resolution,
#               also parameter-identical to the anchor.
#
# The two directed rungs are deliberately param-neutral so a win is attributable to
# feature quality, not parameter count; test_models.jl asserts the two equalities
# and the width inequality.
#
# DilConvBlock is defined here rather than reused because the contract ConvBlock
# (src/model.jl, byte-shared with ml_classifier, iws-6) takes no dilation kwarg and
# must not be edited. width_net/stride1_net do reuse the contract SAR_CNN/ConvBlock.
# All three rely on SAR_CNN/ConvBlock/AggBlock/ClassifierBlock already being in
# scope - include src/model.jl first (the test and the A5 driver do).

using Lux, LuxCore, NNlib

struct DilConvBlock <: LuxCore.AbstractLuxContainerLayer{(:conv, :bn, :pool)}
    conv::Conv
    bn::BatchNorm
    pool::Union{MaxPool, Nothing}
end

function DilConvBlock(kernel, in_ch, out_ch; stride=(1, 1), pad=0, dilation=(1, 1),
                      pool_size=nothing)
    conv = Conv(kernel, in_ch => out_ch; stride=stride, pad=pad, dilation=dilation)
    bn = BatchNorm(out_ch)
    pool = isnothing(pool_size) ? nothing : MaxPool(pool_size)
    return DilConvBlock(conv, bn, pool)
end

function (cb::DilConvBlock)(x, ps, st)
    y, st_conv = cb.conv(x, ps.conv, st.conv)
    y, st_bn = cb.bn(y, ps.bn, st.bn)
    y = relu.(y)
    if cb.pool !== nothing
        y, st_pool = cb.pool(y, ps.pool, st.pool)
    else
        st_pool = NamedTuple()
    end
    return y, (conv=st_conv, bn=st_bn, pool=st_pool)
end

function width_net(mult::Int=2)
    block1 = ConvBlock((7, 7), 1, 16mult; stride=(2, 2), pad=3)
    block2 = ConvBlock((5, 5), 16mult, 32mult; stride=(1, 1), pad=2, pool_size=(2, 2))
    block3 = ConvBlock((3, 3), 32mult, 64mult; stride=(1, 1), pad=1, pool_size=(2, 2))
    return SAR_CNN(block1, block2, block3, AggBlock(), ClassifierBlock(64mult))
end

# Capacity-ladder rungs (A5b, D41): width escalated along the same uniform multiplier
# the A5 m=2 probe used, m=3 at the draft net's parameter scale (290,657 vs 283,329) and
# m=4 past it (512,449). They exceed the draft scale on purpose - the stopping rule and
# the train-dev overfitting read police the 4,466-positive budget, the curve sets the top.
width3_net() = width_net(3)
width4_net() = width_net(4)

function stride1_net()
    block1 = ConvBlock((7, 7), 1, 16; stride=(1, 1), pad=3)
    block2 = ConvBlock((5, 5), 16, 32; stride=(1, 1), pad=2, pool_size=(2, 2))
    block3 = ConvBlock((3, 3), 32, 64; stride=(1, 1), pad=1, pool_size=(2, 2))
    return SAR_CNN(block1, block2, block3, AggBlock(), ClassifierBlock(64))
end

function dilated_net()
    block1 = DilConvBlock((7, 7), 1, 16; stride=(2, 2), pad=3)
    block2 = DilConvBlock((5, 5), 16, 32; stride=(1, 1), pad=4, dilation=(2, 2), pool_size=(2, 2))
    block3 = DilConvBlock((3, 3), 32, 64; stride=(1, 1), pad=2, dilation=(2, 2), pool_size=(2, 2))
    return Chain(block1, block2, block3, AggBlock(), ClassifierBlock(64))
end
