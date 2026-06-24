# losses.jl — the class-weighted BCE that carries each cell's effective training prior (D26).
#
# The ratio lever is realised here and ONLY here: minibatch composition is fixed 1:1 (data.jl),
# the negative draw never encodes the prior, and the prior is set by reweighting the two classes
# in the loss. Reweighting (not resampling) is uniform across cells so ratio stays orthogonal to
# variety, and the fixed 1:1 batch keeps BatchNorm comparable across pool sizes (D26).

using Statistics: mean

# Importance weights that make a fixed 1:1 batch an unbiased estimate of the risk under a target
# positive prior π: each class is scaled by target/sampling, sampling = 0.5, so w = 2·target.
# Two consequences the gating test pins: on a 50/50 batch the mean weight is 1 for any π (so the
# loss scale, and the fixed LR, stay comparable across cells), and the population minimiser of the
# weighted loss is exactly π.
class_weights(π::Real) = (w_pos = 2 * π, w_neg = 2 * (1 - π))

# A cell's effective training prior. Balanced is 0.5; operational is the train split's natural
# positive fraction (D26) — read off the frozen manifest counts, never hard-coded, so the manifest
# stays the single source of truth. Distinct from the 0.05 scoring prior (D05).
function effective_prior(ratio::Symbol, n_train_pos::Integer, n_train_neg::Integer)
    ratio === :balanced    && return 0.5
    ratio === :operational && return n_train_pos / (n_train_pos + n_train_neg)
    error("unknown ratio $ratio")
end

# Class-weighted BCE on probabilities (SAR_CNN emits a sigmoid), clamped off 0 and 1 so the log
# stays finite under any score. ŷ is the model output (any shape), y the 0/1 labels; positives
# carry w_pos, negatives w_neg. Mean over the batch. Kept all-Float32 so the device path is not
# silently promoted to Float64.
function weighted_bce(ŷ, y; w_pos::Real, w_neg::Real, ϵ::Float32 = 1f-7)
    p  = clamp.(vec(ŷ), ϵ, 1f0 - ϵ)
    yv = vec(y)
    wp, wn = Float32(w_pos), Float32(w_neg)
    w  = ifelse.(yv .> 0.5f0, wp, wn)
    return mean(@. -w * (yv * log(p) + (1f0 - yv) * log(1f0 - p)))
end
