# Verbatim copy of serialize_model from iws-services
# services/ml_trainer/src/artifacts.jl. The frozen envelope: a JLD2 file with
# keys model/ps/st, ps/st saved CPU-resident, st left raw (the loader applies
# LuxCore.testmode itself). The provenance keys are optional for loadability but
# kept for parity with the platform writer. Returns bytes; a caller that wants a
# file on disk writes them (e.g. write(path, serialize_model(...))).

using JLD2

"""
    serialize_model(model, ps, st, metrics, created_utc) -> Vector{UInt8}

Serialize the trained model to JLD2 bytes under the same keys the source
pipeline (and ml_classifier's loader) expect — `model`, `ps`, `st` —
alongside a few headline training fields for provenance. JLD2 writes to a
file, so we round-trip through a tempfile and return its bytes for upload.
"""
function serialize_model(model, ps, st, metrics, created_utc::String)
    path, io = mktemp()
    close(io)
    try
        jldsave(path;
            model=model,
            ps=ps,
            st=st,
            train_loss=metrics.train_loss,
            val_loss=metrics.val_loss,
            epochs=metrics.epochs_run,
            created_utc=created_utc,
        )
        return read(path)
    finally
        rm(path; force=true)
    end
end
