# Verbatim copy of iws-services services/ml_trainer/src/model.jl. The promotion
# contract freezes this file: changes belong on the platform, not here (see the
# data-contract spec). Defined in Main, not a module, so a saved checkpoint tags
# its model as Main.SAR_CNN and ml_classifier can reconstruct it.

using Lux, LuxCore, NNlib
using Statistics: mean

# SAR_CNN — the binary internal-wave classifier, ported verbatim (in
# architecture) from IWS_Julia_Pipeline/src/training/train_gpu.jl so that a
# model trained here loads in the same Lux ecosystem the original pipeline
# used. Three Conv→BatchNorm→ReLU(→MaxPool) blocks downsample a 256×256×1
# grayscale tile, a global-average AggBlock collapses the spatial dims, and a
# small Dense→Dropout→Dense head emits one sigmoid probability per image.
#
# The blocks are spelled out as explicit Lux container layers (rather than a
# Chain) to match the source and to keep the saved `model` struct a plain,
# self-describing type the inference side can reconstruct.

const INPUT_SIZE = (256, 256)

struct ConvBlock <: LuxCore.AbstractLuxContainerLayer{(:conv, :bn, :pool)}
    conv::Conv
    bn::BatchNorm
    pool::Union{MaxPool, Nothing}
end

function ConvBlock(kernel, in_ch, out_ch; stride=(1, 1), pad=0, pool_size=nothing)
    conv = Conv(kernel, in_ch => out_ch; stride=stride, pad=pad)
    bn = BatchNorm(out_ch)
    pool = isnothing(pool_size) ? nothing : MaxPool(pool_size)
    return ConvBlock(conv, bn, pool)
end

function (cb::ConvBlock)(x, ps, st)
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

struct AggBlock <: LuxCore.AbstractLuxLayer end

function (ab::AggBlock)(x, ps, st)
    y = sum(x, dims=(1, 2)) ./ (size(x, 1) * size(x, 2))
    y = reshape(y, :, size(y, 4))
    return y, NamedTuple()
end

struct ClassifierBlock <: LuxCore.AbstractLuxContainerLayer{(:dense1, :dropout, :dense2)}
    dense1::Dense
    dropout::Dropout
    dense2::Dense
end

function ClassifierBlock(in_features::Int; dropout_rate=0.3f0)
    return ClassifierBlock(Dense(in_features, 32), Dropout(dropout_rate), Dense(32, 1))
end

function (cb::ClassifierBlock)(x, ps, st)
    y, st1 = cb.dense1(x, ps.dense1, st.dense1)
    y, st_do = cb.dropout(y, ps.dropout, st.dropout)
    y, st2 = cb.dense2(y, ps.dense2, st.dense2)
    y = sigmoid.(y)
    return y, (dense1=st1, dropout=st_do, dense2=st2)
end

struct SAR_CNN <: LuxCore.AbstractLuxContainerLayer{(:block1, :block2, :block3, :agg, :classifier)}
    block1::ConvBlock
    block2::ConvBlock
    block3::ConvBlock
    agg::AggBlock
    classifier::ClassifierBlock
end

function SAR_CNN()
    block1 = ConvBlock((7, 7), 1, 16; stride=(2, 2), pad=3)
    block2 = ConvBlock((5, 5), 16, 32; stride=(1, 1), pad=2, pool_size=(2, 2))
    block3 = ConvBlock((3, 3), 32, 64; stride=(1, 1), pad=1, pool_size=(2, 2))
    return SAR_CNN(block1, block2, block3, AggBlock(), ClassifierBlock(64))
end

function (m::SAR_CNN)(x, ps, st)
    y, st1 = m.block1(x, ps.block1, st.block1)
    y, st2 = m.block2(y, ps.block2, st.block2)
    y, st3 = m.block3(y, ps.block3, st.block3)
    y, st4 = m.agg(y, ps.agg, st.agg)
    y, st5 = m.classifier(y, ps.classifier, st.classifier)
    return y, (block1=st1, block2=st2, block3=st3, agg=st4, classifier=st5)
end

"""
    binary_cross_entropy(y_pred, y_true; ϵ=1f-8) -> Float32

Mean BCE with the predictions clamped to `[ϵ, 1-ϵ]`, matching the source
pipeline. The clamp keeps `log` finite when a sigmoid saturates to an
exact 0 or 1, which is the difference between a finite gradient step and a
NaN that poisons the rest of training.
"""
function binary_cross_entropy(y_pred, y_true; ϵ=1.0f-8)
    if size(y_true) != size(y_pred)
        y_true = reshape(y_true, size(y_pred))
    end
    y_pred_safe = clamp.(y_pred, ϵ, 1.0f0 - ϵ)
    -mean(y_true .* log.(y_pred_safe) .+ (1.0f0 .- y_true) .* log.(1.0f0 .- y_pred_safe))
end
