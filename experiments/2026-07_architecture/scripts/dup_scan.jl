# dup_scan.jl — exact-duplicate scan over the validated dataset.
#
# Question: are there scenes in the validated set whose pixels are byte-for-byte
# identical to another scene but filed under a different serial_id — i.e. the same
# acquisition ingested twice, masquerading as two independent observations? SAR speckle
# re-randomises every pass, so two genuine acquisitions of one site are never pixel
# identical (proven on the 2023-07-05/07-17 pair); a true byte-collision can therefore
# only be a duplication, not a repeating sea.
#
# Method: MinIO returns each object's ETag, which for these single-part PNGs is the md5
# (verified against a known scene before trusting it). So we get a content hash for every
# object straight from a recursive listing — no pixels downloaded — group the validated
# keys by hash, and report any hash carried by two or more distinct keys.
#
# Inputs are webtop-local working data, not in git: dataset_keys (serial,label,split,
# s3_file) passed as the one argument. mcli and julia both need full paths under a
# non-login SSH shell.

using JSON3, CSV, DataFrames

const MCLI  = "/usr/local/bin/mcli"
const PROBE = "s1wv/Sentinel-1/SAR/WV_SLC__1S/2023/07/05/" *
              "s1a-wv1-slc-vv-20230705t175535-20230705t175538-049291-05ed5a-025.png"
const PROBE_MD5 = "bff05f7428437a69ff7748879dbe2e64"

keys_path() = length(ARGS) >= 1 ? ARGS[1] :
    error("usage: julia dup_scan.jl <dataset_keys.csv>")

function load_validated(path)
    df = CSV.read(path, DataFrame)
    Dict(String(r.s3_file) => (serial = r.serial_id, label = r.label, split = String(r.split))
         for r in eachrow(df))
end

# Stream the whole bucket once; keys come back relative to the bucket root, which is the
# same form as dataset_keys.s3_file. Folders carry no etag and are skipped.
function bucket_etags()
    et = Dict{String,String}()
    sample = String[]
    for line in eachline(`$MCLI ls --recursive --json iws/iws/`)
        isempty(strip(line)) && continue
        o = JSON3.read(line)
        (haskey(o, :etag) && haskey(o, :key)) || continue
        k = String(o.key)
        et[k] = String(o.etag)
        length(sample) < 3 && push!(sample, k)
    end
    return et, sample
end

function main()
    valid = load_validated(keys_path())
    println("validated scenes: ", length(valid))

    allet, sample = bucket_etags()
    println("bucket objects listed: ", length(allet))
    println("sample bucket keys:"); foreach(k -> println("    ", k), sample)

    # fail loud if the key form doesn't line up, rather than silently finding nothing
    if !haskey(allet, PROBE)
        println("\nPROBE KEY NOT FOUND — bucket key form differs from s3_file; not proceeding.")
        return
    end
    println("\nETag cross-check: probe -> ", allet[PROBE],
            allet[PROBE] == PROBE_MD5 ? "  (== known md5, good)" : "  (!! mismatch)")

    present = [k for k in keys(valid) if haskey(allet, k)]
    println("validated keys found in bucket: ", length(present),
            "  | missing: ", length(valid) - length(present))

    # any non-md5 etag would mean a multipart object and break the equality assumption
    byhash = Dict{String,Vector{String}}()
    for k in present
        push!(get!(byhash, allet[k], String[]), k)
    end
    nonmd5 = count(h -> !occursin(r"^[0-9a-f]{32}$", h), keys(byhash))
    nonmd5 == 0 || println("WARNING: $nonmd5 non-md5 etags among validated keys (multipart?)")

    dups = sort([(h, ks) for (h, ks) in byhash if length(ks) > 1]; by = x -> -length(x[2]))
    involved = isempty(dups) ? 0 : sum(length(ks) for (_, ks) in dups)
    println("\n=== result ===")
    println("duplicate hash groups (>=2 distinct validated keys): ", length(dups))
    println("validated scenes involved in a duplicate: ", involved)

    for (h, ks) in dups
        println("\nmd5 $h  x$(length(ks))")
        for k in sort(ks)
            v = valid[k]
            println("    serial $(v.serial)  label $(v.label)  split $(v.split)  $k")
        end
    end
    isempty(dups) && println("\nno byte-identical scenes filed under distinct serials — clean.")
end

main()
