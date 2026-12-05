# 7M two-stream, NuFI-matched IC (±1 beams, n = 0.5, T = 0.16, density seed 1e-3, k = 0.5).
#   julia --project examples/twostream.jl [weno|conservative] [nx] [out_dir]
include(joinpath(@__DIR__, "common.jl"))

scheme = length(ARGS) > 0 ? ARGS[1] : "weno"
nx = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 128
out = length(ARGS) > 2 ? ARGS[3] : joinpath(@__DIR__, "..", "runs", "twostream7_$(scheme)_$(nx)")
N, k, T0, alpha, t_end = 7, 0.5, 0.16, 1e-3, 40.0
g = Grid(nx, 2pi / k)
rho = @. 0.5 * (1 + alpha * cos(k * g.x))
U = [maxwellian_raw(N, rho, fill(s, nx), T0 .* rho, s) for s in (1.0, -1.0)]
sps = scheme == "weno" ? [WenoSpecies(N, nx; V=s, vt=sqrt(T0)) for s in (1.0, -1.0)] :
                         [ConsSpecies(N, nx; V=s, vt=sqrt(T0), CFL=0.1) for s in (1.0, -1.0)]
stepper = scheme == "weno" ? step_ssprk104! : step_rk4!

run!(System(g, sps, U); n_steps=2, stepper=stepper)          # compile
sys = System(g, sps, U)
ts, amp, en, Ps, Hs, nan_t = simulate(sys, t_end, out; stepper=stepper,
                                      info=["case" => "twostream", "param" => 0.0, "N" => N, "scheme" => scheme])
@printf("momentum: P(0) = %.3e, max |P - P(0)| = %.2e\n", Ps[1], maximum(abs, Ps .- Ps[1]))
for tc in (10.0, 20.0, 25.0, 30.0, ts[end])
    i = searchsortedlast(ts, tc)
    @printf("energy drift at t = %6.2f: (H - H0)/H0 = %+.3e   |E_k| = %.3e\n", ts[i], (Hs[i] - Hs[1]) / Hs[1], amp[i])
end
scheme == "weno" && println("MOOD cells, shrunk cells, speed fallbacks, unrecoverable: ", sum(sp.stats for sp in sys.species))
