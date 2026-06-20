# Verbatim copy of the preprocessing recipe from iws-services
# services/ml_trainer/src/data.jl (preprocess_image, stack_tiles) — the same
# chain ml_classifier runs at serve time, so train- and serve-time preprocessing
# cannot drift. The [0, 1] range falls out of Images' N0f8 semantics (Gray of an
# 8-bit PNG is byte/255; Float32 extracts that); do not add an explicit /255 or
# any contrast stretch. INPUT_SIZE comes from model.jl, so include this after it.

using Images, FileIO, ImageTransformations

# A single preprocessed tile: 256×256 grayscale intensities in [0, 1].
const Tile = Matrix{Float32}

"""
    preprocess_image(bytes) -> Tile

Decode PNG bytes, force grayscale, and resize to 256×256 Float32 in
[0, 1] — byte-for-byte the same recipe ml_classifier feeds the model at
inference, so train- and serve-time preprocessing cannot drift.
"""
function preprocess_image(bytes::Vector{UInt8})::Tile
    img = imresize(Gray.(load(IOBuffer(bytes))), INPUT_SIZE)
    return Float32.(img)
end

# Pack a vector of tiles into the (W, H, C, N) Float32 array Lux expects.
# An empty vector yields a zero-sample array of the right shape rather than
# erroring, so a degenerate class flows through training as "no samples".
function stack_tiles(tiles::Vector{Tile})
    batch = Array{Float32}(undef, INPUT_SIZE..., 1, length(tiles))
    for (i, t) in enumerate(tiles)
        batch[:, :, 1, i] = t
    end
    return batch
end
