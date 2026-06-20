# Smoke test for the promotion contract (iws-6 / TRACKER S1). Loads a real
# trainer checkpoint, confirms it reconstructs as Main.SAR_CNN, runs the
# documented preprocessing + forward pass, and round-trips a fresh save back
# through serialize_model. Run under the lab's pinned 1.10.11 environment:
#
#   julia --project=. scripts/smoke_contract.jl <checkpoint.jld2> [<image.png>]
#
# Pass a real WV vignette as the second argument to exercise the N0f8 -> [0,1]
# normalisation chain; without it the forward pass runs on a synthetic tile and
# normalisation is left unverified (the script says so).

using JLD2, LuxCore

const HERE = @__DIR__
const ROOT = dirname(HERE)

# Contract: the model type must live in Main, not a wrapping module, or JLD2
# reconstructs Lab.SAR_CNN and ml_classifier cannot load the checkpoint. The
# platform includes these into Main too; we mirror that.
include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(ROOT, "src", "preprocess.jl"))
include(joinpath(ROOT, "src", "serialize.jl"))

# The reader's contract, lifted from ml_classifier load_model: the three keys
# must be present or the checkpoint is not trainer format.
function load_checkpoint(path)
    data = JLD2.load(path)
    for k in ("model", "ps", "st")
        haskey(data, k) || error("checkpoint missing key '$k' (has: " *
                                  join(sort(collect(keys(data))), ", ") * ")")
    end
    return data["model"], data["ps"], data["st"]
end

function main()
    isempty(ARGS) && error("usage: julia --project=. scripts/smoke_contract.jl " *
                           "<checkpoint.jld2> [<image.png>]")
    ckpt = ARGS[1]
    isfile(ckpt) || error("checkpoint not found: $ckpt")

    println("loading checkpoint: ", ckpt)
    t = @elapsed (model, ps, st) = load_checkpoint(ckpt)
    println("  loaded in ", round(t; digits=2), "s")

    mt = typeof(model)
    println("  model type: ", mt)
    mt === Main.SAR_CNN || error("model is $mt, not Main.SAR_CNN — promotion would break")
    println("  reconstructs as Main.SAR_CNN")

    st_inf = LuxCore.testmode(st)

    tile = if length(ARGS) >= 2
        img = ARGS[2]
        isfile(img) || error("image not found: $img")
        println("preprocessing real image: ", img)
        preprocess_image(read(img))
    else
        println("no image argument — using a synthetic tile; normalisation NOT exercised")
        rand(Float32, INPUT_SIZE...)
    end
    println("  tile ", size(tile), " range [",
            round(minimum(tile); digits=4), ", ", round(maximum(tile); digits=4), "]")

    batch = stack_tiles([tile])
    println("  batch ", size(batch))
    t_fwd = @elapsed (y, _) = model(batch, ps, st_inf)
    conf = only(y)
    println("  forward output ", round(conf; digits=6), " in ", round(t_fwd; digits=3), "s")
    (isfinite(conf) && 0.0f0 <= conf <= 1.0f0) ||
        error("forward output is not a finite probability: $conf")
    println("  forward pass OK")

    # Writer round-trip: a fresh save through serialize_model must reload with the
    # same keys, reconstruct as Main.SAR_CNN, and reproduce the output bit-for-bit
    # (well within tolerance) — proves the lab writes a loadable envelope.
    println("round-tripping through serialize_model")
    dummy = (train_loss = 0.0f0, val_loss = 0.0f0, epochs_run = 0)
    bytes = serialize_model(model, ps, st, dummy, "1970-01-01T00:00:00Z")
    tmp, io = mktemp()
    close(io)
    try
        write(tmp, bytes)
        m2, ps2, st2 = load_checkpoint(tmp)
        typeof(m2) === Main.SAR_CNN ||
            error("round-tripped model is $(typeof(m2)), not Main.SAR_CNN")
        y2, _ = m2(batch, ps2, LuxCore.testmode(st2))
        println("  round-trip output ", round(only(y2); digits=6))
        isapprox(only(y2), conf; atol=1.0f-6) ||
            error("round-trip changed the output: $(only(y2)) vs $conf")
        println("  round-trip OK")
    finally
        rm(tmp; force=true)
    end

    println()
    println("smoke_contract: all checks passed")
end

main()
