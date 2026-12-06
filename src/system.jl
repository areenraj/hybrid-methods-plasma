# Species coupled through one electrostatic field.

struct System{S,G}
    grid::G
    species::Vector{S}
    U::Vector{Matrix{Float64}}
    field::Symbol                 # :electron (dE/dx = 1 - Σn) or :boltzmann (ion acoustic)
    background::Float64
    E::Vector{Float64}
    n::Vector{Float64}
    k::NTuple{4,Vector{Matrix{Float64}}}
    tmp::Vector{Matrix{Float64}}
end

function System(grid, species, U; field=:electron, background=1.0)
    z() = [zero(u) for u in U]
    return System(grid, species, [copy(u) for u in U], field, background, zeros(grid.nx), zeros(grid.nx),
                  (z(), z(), z(), z()), z())
end

Base.show(io::IO, sys::System) =
    print(io, "System(", length(sys.species), " × ", eltype(sys.species), ", nx = ", sys.grid.nx, ", field = :", sys.field, ")")

function efield!(sys::System, Us)
    fill!(sys.n, 0.0)
    for U in Us
        sys.n .+= view(U, :, 1)
    end
    if sys.field === :electron
        poisson_e!(sys.E, sys.grid, sys.n; background=sys.background)
    else
        poisson_ion!(sys.E, sys.grid, sys.n; background=sys.background)
    end
    return sys.E
end

function rhs_all!(dUs, sys::System, Us)
    E = efield!(sys, Us)
    for (s, sp) in enumerate(sys.species)
        rhs!(dUs[s], sp, sys.grid, Us[s], E)
    end
    return dUs
end

compute_dt(sys::System) = minimum(compute_dt(sp, U, sys.grid) for (sp, U) in zip(sys.species, sys.U))

"""Classical RK4, as in the Python drivers."""
function step_rk4!(sys::System, dt)
    k1, k2, k3, k4 = sys.k
    U, V = sys.U, sys.tmp
    rhs_all!(k1, sys, U)
    for s in eachindex(U); @. V[s] = U[s] + 0.5 * dt * k1[s]; end
    rhs_all!(k2, sys, V)
    for s in eachindex(U); @. V[s] = U[s] + 0.5 * dt * k2[s]; end
    rhs_all!(k3, sys, V)
    for s in eachindex(U); @. V[s] = U[s] + dt * k3[s]; end
    rhs_all!(k4, sys, V)
    for s in eachindex(U); @. U[s] = U[s] + (dt / 6.0) * (k1[s] + 2.0 * k2[s] + 2.0 * k3[s] + k4[s]); end
    return sys
end

"""|E_k| of the first mode (normalised like NuFI) and field energy ½∫E² dx."""
function field_diagnostics(sys::System)
    E = efield!(sys, sys.U)
    g = sys.grid
    forward!(g, E)
    return abs(g.c[2]) * 2 / g.nx, 0.5 * sum(abs2, E) * g.dx
end

"""Advance to t_end (or n_steps). Returns (t, |E_k|, field energy, NaN or the time of the last finite state)."""
function run!(sys::System; t_end=Inf, n_steps=typemax(Int), verbose=false, stepper=step_rk4!)
    t = 0.0
    a, e = field_diagnostics(sys)
    ts, amp, en = [t], [a], [e]
    nan_t = NaN
    backup = [copy(u) for u in sys.U]
    n = 0
    while t < t_end && n < n_steps
        dt = compute_dt(sys)
        t + dt > t_end && (dt = t_end - t)
        foreach(copyto!, backup, sys.U)
        stepper(sys, dt)
        if !all(all(isfinite, u) for u in sys.U)
            foreach(copyto!, sys.U, backup)
            nan_t = t
            break
        end
        t += dt
        n += 1
        a, e = field_diagnostics(sys)
        push!(ts, t); push!(amp, a); push!(en, e)
        verbose && n % 5000 == 0 && @printf("t = %7.3f  |E_k| = %.3e  dt = %.2e\n", t, a, dt)
    end
    return ts, amp, en, nan_t
end
