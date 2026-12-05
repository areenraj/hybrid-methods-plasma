# Shared driver for the example scripts: runs a System and writes traces and state snapshots for scripts/plot_*.py.
using LandauFluid, Printf
import LandauFluid: compute_dt, field_diagnostics, efield!, raw_to_central, row

primitives(::LegacySpecies, U, i) = (U[i, 1], U[i, 2] / U[i, 1], U[i, 3] / U[i, 1], U[i, 4])

function primitives(sp::Union{ConsSpecies{N},WenoSpecies{N}}, A, i) where {N}
    W, rho, w = raw_to_central(row(Val(N), A, i), 0.0)
    return W[1], sp.V + w, W[3] / rho, W[4]
end

"""Run to t_end; every step records |E_k|, field energy and (if defined) momentum and energy; every snap_dt
records ρ, u, T, q per species and E(x). Writes .npy files and info.txt to `out`; returns the traces."""
function simulate(sys, t_end, out; stepper=step_ssprk104!, snap_dt=0.25, info=Pair[])
    has_inv = sys.field === :electron && applicable(invariants, sys)   # Boltzmann electrons carry energy not tracked here
    nx, ns = sys.grid.nx, length(sys.species)
    t = 0.0
    a, e = field_diagnostics(sys)
    P, H = has_inv ? invariants(sys) : (NaN, NaN)
    ts, amp, en, Ps, Hs = [t], [a], [e], [P], [H]
    snap_t, snap_prim, snap_E = Float64[], Array{Float64,3}[], Vector{Float64}[]
    function snapshot!()
        prim = zeros(nx, 4, ns)
        for (s, (sp, U)) in enumerate(zip(sys.species, sys.U)), i in 1:nx
            prim[i, :, s] .= primitives(sp, U, i)
        end
        push!(snap_t, t)
        push!(snap_prim, prim)
        push!(snap_E, copy(efield!(sys, sys.U)))
    end
    snapshot!()
    next_snap = snap_dt
    backup = [copy(u) for u in sys.U]
    nan_t = NaN
    wall = @elapsed while t < t_end
        dt = min(compute_dt(sys), t_end - t)
        foreach(copyto!, backup, sys.U)
        stepper(sys, dt)
        if !all(all(isfinite, u) for u in sys.U)
            foreach(copyto!, sys.U, backup)
            nan_t = t
            break
        end
        t += dt
        a, e = field_diagnostics(sys)
        P, H = has_inv ? invariants(sys) : (NaN, NaN)
        push!(ts, t); push!(amp, a); push!(en, e); push!(Ps, P); push!(Hs, H)
        if t >= next_snap - 1e-12
            snapshot!()
            next_snap += snap_dt
        end
    end
    snap_t[end] == t || snapshot!()

    mkpath(out)
    for (name, v) in (("t", ts), ("amp", amp), ("E_energy", en), ("nan_time", [nan_t]), ("x", sys.grid.x),
                      ("snap_t", snap_t), ("snap_prim", cat(snap_prim...; dims=4)), ("snap_E", hcat(snap_E...)))
        write_npy(joinpath(out, name * ".npy"), v)
    end
    if has_inv
        write_npy(joinpath(out, "momentum.npy"), Ps)
        write_npy(joinpath(out, "energy.npy"), Hs)
    end
    open(joinpath(out, "info.txt"), "w") do io
        for (k, v) in info
            println(io, k, " = ", v)
        end
        println(io, "species = ", ns)
        println(io, "nx = ", nx)
    end
    n = length(ts) - 1
    @printf("t_end = %.4f, steps = %d, wall = %.2f s (%.1f µs/step incl. diagnostics), NaN at %s\n", ts[end], n, wall,
            1e6 * wall / n, nan_t)
    println("-> ", out)
    return ts, amp, en, Ps, Hs, nan_t
end
