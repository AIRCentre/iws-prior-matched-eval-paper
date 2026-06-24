# Gating test for summarise_probe.jl (S6, iws-1). The two load-bearing pieces are the
# plateau detector and the budget arithmetic — pinned on synthetic curves so the
# total_steps recommendation cannot drift. CPU only, no GPU, no manifest (main is not run);
# safe to run while the probe trains on the card.
#
#   julia --project=<harness> experiments/2026-06_prior-aware-retrain/scripts/test_summarise_probe.jl

using Test

include(joinpath(@__DIR__, "summarise_probe.jl"))

@testset "plateau_onset (smoothed, sustained-hold)" begin
    s8 = collect(1000:1000:8000)

    # clean rise then flat: knee where the smoothed band holds 3 evals (defaults w=3, tol=0.01)
    pl = plateau_onset(s8, [0.80, 0.88, 0.92, 0.95, 0.96, 0.965, 0.962, 0.964])
    @test pl.S == 6000 && pl.sustained

    # a lone high spike (0.99) is smoothed away, so it can't make the band unreachable
    pl2 = plateau_onset(s8, [0.80, 0.90, 0.95, 0.955, 0.99, 0.95, 0.953, 0.951])
    @test pl2.S == 5000 && pl2.sustained

    # converged but a low final eval (0.94 crater) must NOT trip "not settled" (the D29 fix)
    pl3 = plateau_onset(s8, [0.80, 0.90, 0.95, 0.97, 0.972, 0.971, 0.973, 0.94])
    @test pl3.S == 5000 && pl3.sustained

    # still climbing, never holds 3 in band -> not settled (probe too short)
    pl4 = plateau_onset(collect(1000:1000:5000), [0.70, 0.78, 0.85, 0.90, 0.95])
    @test !pl4.sustained

    # flat from the first eval -> onset at the first step
    pl5 = plateau_onset(collect(1000:1000:5000), [0.895, 0.90, 0.905, 0.898, 0.902])
    @test pl5.S == 1000 && pl5.sustained

    # one eval cannot establish a hold -> not settled
    @test !plateau_onset([3000], [0.9]).sustained
end

@testset "recommend_budget" begin
    r = recommend_budget(8000, 81104, 32)
    @test r.epoch == cld(81104, 16)        # 5069 at batch 32
    @test r.total == 8000 + r.epoch        # 13069
    @test !r.floor_binds
    @test recommend_budget(1, 81104, 128).epoch == cld(81104, 64)   # 1268, the deployed-128 epoch
end

@testset "parse_curve" begin
    p = tempname() * ".csv"
    open(p, "w") do io
        println(io, "cell,step,dev_auc,dev_ap,dev_prec_at_080,dev_recall_at_080,dev_bce")
        println(io, "A,1000,0.9071,0.30,0.2162,0.81,0.3967")
        println(io, "A,2000,0.9144,0.32,0.2320,0.82,0.3874")
    end
    rows = parse_curve(p)
    @test length(rows) == 2
    @test rows[1].cell === :A && rows[1].step == 1000
    @test rows[2].auc == 0.9144

    pbad = tempname() * ".csv"
    open(pbad, "w") do io; println(io, "wrong,header,here"); end
    @test_throws ErrorException parse_curve(pbad)
end
