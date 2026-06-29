#!/usr/bin/env julia
# read_gem_p.jl - reads the learned GeM exponent p from each iteration-3 gem checkpoint and
# writes it with provenance (iws-12, AH3 mechanism read). p ~ 1 is average pooling, large p
# approaches max pooling, so the value names where on that continuum gem settled. Read-only,
# CPU: loads only the ps group (a plain NamedTuple of arrays), never the model object, so no
# Lux types and no CUDA. Runs under the harness env (it carries JLD2); that env has no JSON3,
# so the small flat result is hand-emitted. Values land in results/gem_p.json; decisions.md
# and FINDINGS point here.
#
#   julia --project=<harness> read_gem_p.jl

using JLD2, Statistics, Dates

const HERE  = @__DIR__
const EXP3  = normpath(joinpath(HERE, ".."))
const ROOT  = normpath(joinpath(EXP3, "..", ".."))
const RUNS  = joinpath(EXP3, "results", "runs")
const OUT   = joinpath(EXP3, "results", "gem_p.json")
const SEEDS = [11, 23, 41, 59, 83]
const INIT_P = 3.0                       # GeMBlock init exponent (models/candidates.jl)

# first field named :p in a nested NamedTuple - GeMBlock's only parameter; conv/dense carry
# weight/bias, BatchNorm scale/bias, so :p is unambiguous in these nets
function find_p(x)
    x isa NamedTuple || return nothing
    hasproperty(x, :p) && return x.p
    for v in values(x)
        r = find_p(v)
        r === nothing || return r
    end
    return nothing
end

function read_p(seed)
    ck = jldopen(joinpath(RUNS, "gem_seed$(seed)", "model.jld2"), "r")
    ps = ck["ps"]
    close(ck)
    p = find_p(ps)
    p === nothing && error("no :p leaf in ps for seed $seed (keys $(keys(ps)))")
    length(p) == 1 || error("gem p not length-1 for seed $seed (len $(length(p)))")
    return Float64(p[1])
end

function write_json(path, gen, sha, vals, mn, sdv)
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"generated\": \"$gen\",")
        println(io, "  \"generator\": \"scripts/read_gem_p.jl\",")
        println(io, "  \"harness_sha\": \"$sha\",")
        println(io, "  \"init_p\": $INIT_P,")
        println(io, "  \"mean\": $mn,")
        println(io, "  \"sd\": $sdv,")
        ps = join(["\"$(SEEDS[i])\": $(vals[i])" for i in eachindex(SEEDS)], ", ")
        println(io, "  \"per_seed\": {$ps}")
        println(io, "}")
    end
end

function main()
    vals = [read_p(s) for s in SEEDS]
    sha = try readchomp(`git -C $ROOT rev-parse --short HEAD`) catch; "unknown" end
    write_json(OUT, Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"), sha,
               vals, mean(vals), std(vals))
    println("gem p: mean ", round(mean(vals), digits = 4), " sd ", round(std(vals), digits = 4),
            " (init ", INIT_P, ")")
    for (s, v) in zip(SEEDS, vals); println("  seed $s  p = ", round(v, digits = 4)); end
    println("wrote ", relpath(OUT, ROOT))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
