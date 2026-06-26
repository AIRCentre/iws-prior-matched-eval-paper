# Iteration-3 candidate aggregation heads (AH1, pre-registered). The lever is the
# aggregation mechanism: the deployed AggBlock global-average pool sums the whole
# spatial map, so a diffuse banded confuser (the A4 target, D37) contributes equally
# with a localised ISW signature. Each rung swaps ONLY the aggregation op on the
# promoted width net (m=2; same three conv blocks, same ClassifierBlock(128)), so any
# gain is the mechanism, not capacity - A5b showed +160k params over m=2 bought nothing
# (D42). All three are near-capacity-neutral against the 131,329-param width backbone.
#
# gem_net   - generalised-mean pooling, one learnable exponent p (GeM). p=1 recovers
#             average pooling, p->inf approaches max pooling; the head learns where on
#             that continuum the separation is best. The cheapest test that any
#             non-uniform pooling helps.
# attn_net  - attention pooling: a 1x1 conv scores each location, softmax over H*W, a
#             weighted spatial sum. Lets the head down-weight the diffuse band.
# attn2_net - a 2-layer spatial-attention head (1x1 conv -> ReLU -> 1x1 conv) before the
#             softmax; the within-ladder marginal vs attn_net reads whether the extra
#             layer pays.
#
# Each rung is Chain(b1, b2, b3, <head>, ClassifierBlock(128)) over the width(m=2) blocks,
# re-spelled here (via _width2_blocks) so the iteration is self-contained - width(m=2) is
# frozen (D39/D42), so there is no drift. The contract SAR_CNN/ConvBlock/AggBlock/
# ClassifierBlock must be in scope: include src/model.jl first (the test does). The Chain
# precedent is iteration-2's dilated_net (a non-SAR_CNN container that serialises and runs).
#
# GeMBlock/AttnPool/AttnPool2 are new Lux layers, so test_models.jl asserts the forward
# contract, the near-neutral param counts, and a JLD2 round-trip on each.

using Lux, LuxCore, NNlib, Random
using Statistics: mean

# --- aggregation heads --------------------------------------------------------

# GeM: y_c = (mean_hw max(x, eps)^p)^(1/p). One learnable scalar exponent p, shared
# across channels - the canonical GeM. Per-channel p was the rejected alternative
# (128 params, edges into capacity; the scalar keeps the head a pure mechanism test).
struct GeMBlock <: LuxCore.AbstractLuxLayer
    eps::Float32
    init_p::Float32
end
GeMBlock(; eps = 1.0f-6, init_p = 3.0f0) = GeMBlock(eps, init_p)

LuxCore.initialparameters(::Random.AbstractRNG, g::GeMBlock) = (p = [g.init_p],)
LuxCore.initialstates(::Random.AbstractRNG, ::GeMBlock) = NamedTuple()

function (g::GeMBlock)(x, ps, st)
    p = ps.p[1]
    xc = max.(x, g.eps)
    y = mean(xc .^ p, dims = (1, 2)) .^ (1.0f0 / p)
    y = reshape(y, size(y, 3), size(y, 4))
    return y, st
end

# Single-layer attention pooling: score map s = conv1x1(x) (C->1), softmax over the
# H*W locations, weighted sum of x. The conv carries C+1 params (C weights + bias).
struct AttnPool <: LuxCore.AbstractLuxContainerLayer{(:score,)}
    score::Conv
end
AttnPool(ch::Int) = AttnPool(Conv((1, 1), ch => 1))

function (a::AttnPool)(x, ps, st)
    s, st_s = a.score(x, ps.score, st.score)
    H, W, _, N = size(s)
    w = reshape(softmax(reshape(s, H * W, N); dims = 1), H, W, 1, N)
    y = sum(x .* w, dims = (1, 2))
    y = reshape(y, size(y, 3), N)
    return y, (score = st_s,)
end

# Two-layer attention: conv1x1 (C->hidden), ReLU, conv1x1 (hidden->1), then the same
# softmax-weighted sum. hidden=32 keeps the head ~3% of the backbone (the heaviest rung).
struct AttnPool2 <: LuxCore.AbstractLuxContainerLayer{(:conv1, :conv2)}
    conv1::Conv
    conv2::Conv
end
AttnPool2(ch::Int; hidden::Int = 32) =
    AttnPool2(Conv((1, 1), ch => hidden), Conv((1, 1), hidden => 1))

function (a::AttnPool2)(x, ps, st)
    h, st1 = a.conv1(x, ps.conv1, st.conv1)
    h = relu.(h)
    s, st2 = a.conv2(h, ps.conv2, st.conv2)
    H, W, _, N = size(s)
    w = reshape(softmax(reshape(s, H * W, N); dims = 1), H, W, 1, N)
    y = sum(x .* w, dims = (1, 2))
    y = reshape(y, size(y, 3), N)
    return y, (conv1 = st1, conv2 = st2)
end

# --- width(m=2) backbone, re-spelled (frozen, D39/D42) ------------------------

function _width2_blocks()
    b1 = ConvBlock((7, 7), 1, 32; stride = (2, 2), pad = 3)
    b2 = ConvBlock((5, 5), 32, 64; stride = (1, 1), pad = 2, pool_size = (2, 2))
    b3 = ConvBlock((3, 3), 64, 128; stride = (1, 1), pad = 1, pool_size = (2, 2))
    return b1, b2, b3
end

function gem_net()
    b1, b2, b3 = _width2_blocks()
    return Chain(b1, b2, b3, GeMBlock(), ClassifierBlock(128))
end

function attn_net()
    b1, b2, b3 = _width2_blocks()
    return Chain(b1, b2, b3, AttnPool(128), ClassifierBlock(128))
end

function attn2_net()
    b1, b2, b3 = _width2_blocks()
    return Chain(b1, b2, b3, AttnPool2(128), ClassifierBlock(128))
end
