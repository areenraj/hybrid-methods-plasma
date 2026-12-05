# Validation runs (WENO5-Z / SSPRK(10,4) / MOOD), threaded over runs; analyse with scripts/validation_analysis.py.
#   julia -t 4 --project examples/validation_sweeps.jl [out_dir]
# Each run writes <out>/<case>/<N>__<param>/{t,amp,meta}.npy; meta = [nan_time, wall, steps, MOOD, shrink, fallback, unrecoverable].
using LandauFluid, Printf, FFTW
using Base.Threads
FFTW.set_num_threads(1)

const OUT = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "..", "runs", "validation")
const PLAN_LOCK = ReentrantLock()
grid(nx, L) = lock(() -> Grid(nx, L), PLAN_LOCK)

struct Run
    case::String
    N::Int
    param::Float64
    nx::Int
    L::Float64
    t_end::Float64
    field::Symbol
    beams::Vector{NTuple{4,Float64}}     # (n, V, T, charge)
    eps::Float64
end

const ELECTRON_K = round.(range(0.23, 0.65, length=20), digits=6)
const ION_TAU = round.(range(0.1, 1.25, length=16), digits=6)
const ION_K = 0.0628318530

function runs()
    rs = Run[]
    for N in (5, 6, 7)
        for k in ELECTRON_K
            push!(rs, Run("electron", N, k, 128, 2pi / k, 60.0, :electron, [(1.0, 0.0, 1.0, -1.0)], 0.01))
        end
        for τ in ION_TAU
            push!(rs, Run("ion", N, τ, 256, 2pi / ION_K, 450.0, :boltzmann, [(1.0, 0.0, τ, 1.0)], 0.01))
        end
        push!(rs, Run("twostream", N, 0.0, 128, 4pi, 40.0, :electron, [(0.5, 1.0, 0.16, -1.0), (0.5, -1.0, 0.16, -1.0)], 1e-3))
    end
    push!(rs, Run("bump_on_tail", 7, 0.3, 128, 2pi / 0.3, 60.0, :electron, [(0.9, 0.0, 1.0, -1.0), (0.1, 4.5, 0.25, -1.0)], 1e-3))
    pairs = [(0.1306, 2.2044, 0.4252), (0.2163, 1.6398, 0.2311), (0.1209, 1.1092, 0.1226), (0.0329, 0.6612, 0.0598)]
    push!(rs, Run("eight_beam", 7, 0.5, 128, 4pi, 50.0, :electron, [(n, s * u, T, -1.0) for (n, u, T) in pairs for s in (1.0, -1.0)], 0.01))
    return rs
end

function execute(r::Run)
    g = grid(r.nx, r.L)
    k = 2pi / r.L
    rho0 = @. 1 + r.eps * cos(k * g.x)
    sps = [WenoSpecies(r.N, r.nx; V=V, vt=sqrt(T), charge=q) for (n, V, T, q) in r.beams]
    U = [maxwellian_raw(r.N, n .* rho0, fill(V, r.nx), T .* n .* rho0, V) for (n, V, T, q) in r.beams]
    sys = System(g, sps, U; field=r.field)
    wall = @elapsed t, amp, _, nan_t = run!(sys; t_end=r.t_end, stepper=step_ssprk104!)
    st = sum(sp.stats for sp in sps)
    d = joinpath(OUT, r.case, @sprintf("%d__%.6f", r.N, r.param))
    mkpath(d)
    write_npy(joinpath(d, "t.npy"), t)
    write_npy(joinpath(d, "amp.npy"), amp)
    write_npy(joinpath(d, "meta.npy"), Float64[nan_t, wall, length(t) - 1, st...])
    return wall
end

rs = runs()
execute(Run("electron", 7, 0.5, 32, 4pi, 1.0, :electron, [(1.0, 0.0, 1.0, -1.0)], 0.01))     # compile
order = sortperm(rs; by=r -> -(r.nx * r.t_end * length(r.beams)))                         # longest first
walls = zeros(length(rs))
total = @elapsed @threads :dynamic for j in order
    walls[j] = execute(rs[j])
end
@printf("%d runs on %d threads: %.1f s wall, %.1f s summed run time\n", length(rs), nthreads(), total, sum(walls))
for c in unique(r.case for r in rs)
    @printf("  %-13s %3d runs, %6.1f s\n", c, count(r -> r.case == c, rs), sum(walls[j] for j in eachindex(rs) if rs[j].case == c))
end
