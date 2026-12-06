# Standard cases and the driver that writes run folders for scripts/plot_*.py.

primitives(::LegacySpecies{N}, U, i) where {N} = (U[i, 1], U[i, 2] / U[i, 1], U[i, 3] / U[i, 1], N > 3 ? U[i, 4] : NaN)

function primitives(sp::Union{ConsSpecies{N},WenoSpecies{N}}, A, i) where {N}
    W, rho, w = raw_to_central(row(Val(N), A, i), 0.0)
    return W[1], sp.V + w, W[3] / rho, N > 3 ? W[4] : NaN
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
    return (t=ts, amp=amp, E_energy=en, momentum=Ps, energy=Hs, nan_time=nan_t)
end

const CASES = (twostream=(nx=128, param=0.0, t_end=40.0),
               electron=(nx=128, param=0.5, t_end=60.0),
               ion=(nx=256, param=0.5, t_end=450.0))

bad_case(case) = throw(ArgumentError("case must be :twostream, :electron or :ion, got $(repr(case))"))
case_defaults(case) = haskey(CASES, case) ? CASES[case] : bad_case(case)

"""System of a standard case: :twostream (beams at ±1, n = 0.5, T = 0.16, k = 0.5, seed 1e-3), :electron (Landau
damping, param = k, T = 1) or :ion (ion-acoustic damping with Boltzmann electrons, param = τ, L = 100); seed 1e-2."""
function case_system(case::Symbol; N=7, scheme=:weno, nx=case_defaults(case).nx, param=case_defaults(case).param)
    if case === :twostream
        k, eps, beams, charge, field = 0.5, 1e-3, ((0.5, 1.0, 0.16), (0.5, -1.0, 0.16)), -1.0, :electron
    elseif case === :electron
        k, eps, beams, charge, field = param, 0.01, ((1.0, 0.0, 1.0),), -1.0, :electron
    elseif case === :ion
        k, eps, beams, charge, field = 0.0628318530, 0.01, ((1.0, 0.0, param),), 1.0, :boltzmann
    else
        bad_case(case)
    end
    g = Grid(nx, 2pi / k)
    rho = [@. n * (1 + eps * cos(k * g.x)) for (n, _, _) in beams]
    if scheme === :legacy
        sps = [LegacySpecies(N, nx; vt=sqrt(T), charge=charge) for (_, _, T) in beams]
        U = [maxwellian_state(N, r, V .* r, T .* r) for (r, (_, V, T)) in zip(rho, beams)]
    else
        sps = scheme === :weno ? [WenoSpecies(N, nx; V=V, vt=sqrt(T), charge=charge) for (_, V, T) in beams] :
              scheme === :conservative ? [ConsSpecies(N, nx; V=V, vt=sqrt(T), charge=charge) for (_, V, T) in beams] :
              throw(ArgumentError("scheme must be :weno, :conservative or :legacy"))
        U = [maxwellian_raw(N, r, fill(V, nx), T .* r, V) for (r, (_, V, T)) in zip(rho, beams)]
    end
    return System(g, sps, U; field=field)
end

"""
    run_case(case; N=7, scheme=:weno, nx, param, t_end, out, snap_dt=t_end/160)

Runs a standard case (see `case_system`) through `simulate`. Output goes to `out`, by default
runs/<case><N>_<scheme>_<nx>, with _<param> appended for :electron and :ion. Returns the traces and the final System.
"""
function run_case(case::Symbol; N=7, scheme=:weno, nx=case_defaults(case).nx, param=case_defaults(case).param,
                  t_end=case_defaults(case).t_end, out=nothing, snap_dt=t_end / 160)
    stepper = scheme === :weno ? step_ssprk104! : step_rk4!
    run!(case_system(case; N, scheme, nx, param); n_steps=2, stepper=stepper)     # compile outside the timing
    sys = case_system(case; N, scheme, nx, param)
    name = case === :twostream ? "twostream$(N)_$(scheme)_$(nx)" : "$(case)$(N)_$(scheme)_$(nx)_$(param)"
    r = simulate(sys, t_end, something(out, joinpath(pkgdir(@__MODULE__), "runs", name)); stepper, snap_dt,
                 info=["case" => case, "param" => param, "N" => N, "scheme" => scheme])
    scheme === :weno && println("MOOD cells, shrunk cells, speed fallbacks, unrecoverable: ", sum(sp.stats for sp in sys.species))
    return (; r..., sys)
end
