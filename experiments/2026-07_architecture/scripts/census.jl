# census.jl — leakage-exposure census (coordinates only, no pixels).
#
# Clusters the validated scenes into grid-sized sites and counts how many dev/lockbox
# scenes co-locate with a train scene. This is exposure, an upper bound on leakage:
# sim_sample.jl measures how much of it is actual near-duplication (answer: ~none).
# Reported at three grid sizes to show the figure is not an artefact of the cell size.
#
# Inputs are webtop-local working data, not in git: dataset_keys (serial,label,split,
# s3_file) and the coordinate manifest (serial,...,centre_lon,centre_lat,...).

using Printf
const KEYS = ARGS[1]
const MANI = ARGS[2]

function load()
    lon = Dict{Int,Float64}(); lat = Dict{Int,Float64}()
    open(MANI) do io
        readline(io)
        for l in eachline(io)
            isempty(strip(l)) && continue
            f = split(l, ','); s = parse(Int, f[1])
            lon[s] = parse(Float64, f[7]); lat[s] = parse(Float64, f[8])
        end
    end
    rows = Tuple{Int,String}[]
    open(KEYS) do io
        readline(io)
        for l in eachline(io)
            isempty(strip(l)) && continue
            f = split(strip(l), ','); s = parse(Int, f[1])
            haskey(lon, s) || continue
            push!(rows, (s, String(f[3])))
        end
    end
    return rows, lon, lat
end

function census(rows, lon, lat, grid)
    cells = Dict{Tuple{Int,Int},Vector{String}}()
    for (s, sp) in rows
        key = (round(Int, lat[s] / grid), round(Int, lon[s] / grid))
        push!(get!(cells, key, String[]), sp)
    end
    multi  = count(v -> length(v) > 1, values(cells))
    inmult = sum(length(v) for v in values(cells) if length(v) > 1; init = 0)
    devtr = 0; locktr = 0
    for v in values(cells)
        if "train" in v
            devtr  += count(==("dev"), v)
            locktr += count(==("lockbox"), v)
        end
    end
    return (nsite = length(cells), multi = multi, inmult = inmult, devtr = devtr, locktr = locktr)
end

function main()
    rows, lon, lat = load()
    ndev  = count(x -> x[2] == "dev", rows)
    nlock = count(x -> x[2] == "lockbox", rows)
    @printf("scenes with coords: %d  (dev %d, lockbox %d)\n", length(rows), ndev, nlock)
    for g in (0.02, 0.05, 0.10)
        c = census(rows, lon, lat, g)
        @printf("\ngrid %.2f deg (~%d km): sites %d, recurring %d, scenes in recurring %d\n",
                g, round(Int, g * 111), c.nsite, c.multi, c.inmult)
        @printf("  dev co-located with train:     %5d / %d  (%.0f%%)\n", c.devtr, ndev, 100c.devtr / ndev)
        @printf("  lockbox co-located with train: %5d / %d  (%.0f%%)\n", c.locktr, nlock, 100c.locktr / nlock)
    end
end

main()
