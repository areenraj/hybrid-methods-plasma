# 7M two-stream, NuFI-matched IC (±1 beams, n = 0.5, T = 0.16, density seed 1e-3, k = 0.5), legacy scheme.
#   julia --project examples/twostream_legacy.jl [out_dir]
include(joinpath(@__DIR__, "common.jl"))

out = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "..", "runs", "twostream7_legacy")
N, nx, k, T0, alpha = 7, 128, 0.5, 0.16, 1e-3
g = Grid(nx, 2pi / k)
rho = @. 0.5 * (1 + alpha * cos(k * g.x))
U = [maxwellian_state(N, rho, s .* rho, T0 .* rho) for s in (1.0, -1.0)]
sps = [LegacySpecies(N, nx; vt=sqrt(T0), charge=-1.0, CFL=0.1) for _ in 1:2]

run!(System(g, sps, U); n_steps=20)                          # compile
simulate(System(g, sps, U), 40.0, out; stepper=step_rk4!,
         info=["case" => "twostream", "param" => 0.0, "N" => N, "scheme" => "legacy"])
