# 7M two-stream, NuFI-matched IC (±1 beams, n = 0.5, T = 0.16, density seed 1e-3, k = 0.5), legacy scheme.
#   julia --project examples/twostream_legacy.jl [out_dir]
using LandauFluid, Printf

out = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "..", "runs", "twostream7_legacy")
N, nx, k, T0, alpha = 7, 128, 0.5, 0.16, 1e-3
g = Grid(nx, 2pi / k)
rho = @. 0.5 * (1 + alpha * cos(k * g.x))
U = [maxwellian_state(N, rho, s .* rho, T0 .* rho) for s in (1.0, -1.0)]
sps = [LegacySpecies(N, nx; vt=sqrt(T0), charge=-1.0, CFL=0.1) for _ in 1:2]

sys = System(g, sps, U)
run!(System(g, sps, U); n_steps=20)                 # compile
wall = @elapsed t, amp, en, nan_t = run!(sys; t_end=40.0)
@printf("t_end = %.3f, steps = %d, wall = %.2f s (%.1f µs/step), NaN at %s\n",
        t[end], length(t) - 1, wall, 1e6 * wall / (length(t) - 1), nan_t)

mkpath(out)
write_npy(joinpath(out, "t.npy"), t)
write_npy(joinpath(out, "amp.npy"), amp)
write_npy(joinpath(out, "E_energy.npy"), en)
write_npy(joinpath(out, "nan_time.npy"), [nan_t])
println("-> ", out)
