# Two-stream instability, NuFI-matched IC (±1 beams, n = 0.5, T = 0.16, density seed 1e-3, k = 0.5).
#   julia --project examples/twostream.jl [weno|conservative|legacy] [nx] [N] [out_dir]
using LandauFluid, Printf

scheme = Symbol(get(ARGS, 1, "weno"))
nx = parse(Int, get(ARGS, 2, "128"))
N = parse(Int, get(ARGS, 3, "7"))
r = run_case(:twostream; N, scheme, nx, out=get(ARGS, 4, nothing))
if scheme !== :legacy
    @printf("momentum: P(0) = %.3e, max |P - P(0)| = %.2e\n", r.momentum[1], maximum(abs, r.momentum .- r.momentum[1]))
    for tc in (10.0, 20.0, 25.0, 30.0, r.t[end])
        i = searchsortedlast(r.t, tc)
        @printf("energy drift at t = %6.2f: (H - H0)/H0 = %+.3e   |E_k| = %.3e\n", r.t[i],
                (r.energy[i] - r.energy[1]) / r.energy[1], r.amp[i])
    end
end
