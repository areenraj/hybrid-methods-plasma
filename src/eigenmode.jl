# Exact-eigenmode verification: start a run from a linear eigenmode and fit its frequency.

"""States for eigenvector y of mode k; :legacy gives central lab moments, otherwise raw frame moments."""
function eigenmode_state(form::Symbol, lin::Vector{LinSpecies}, y, g::Grid, k, amp)
    N = lin[1].N
    scale = amp / maximum(abs(y[N*(s-1)+1]) / lin[s].n0 for s in eachindex(lin))
    Us = Matrix{Float64}[]
    for (s, sp) in enumerate(lin)
        ys = y[N*(s-1)+1:N*s] .* scale
        W0 = eq_moments(sp)
        U = zeros(g.nx, N)
        for i in 1:g.nx
            d = real.(ys .* cis(k * g.x[i]))
            rho = sp.n0 + d[1]
            u = sp.V + d[2]
            Wc = [rho; 0.0; [W0[l+1] + d[l+1] for l in 2:N-1]]
            w = u - sp.V
            U[i, :] = form === :legacy ? [rho; rho * u; Wc[3:N]] :
                      [j == 0 ? rho : j == 1 ? rho * w : central_to_raw_k(j, Wc, Wc[j+1], w) for j in 0:N-1]
        end
        push!(Us, U)
    end
    return Us
end

function scheme_species(form::Symbol, lin, nx, CFL)
    N = lin[1].N
    form === :legacy && return [LegacySpecies(N, nx; vt=s.vt, charge=s.charge, CFL=CFL) for s in lin]
    form === :weno && return [WenoSpecies(N, nx; V=s.V, vt=s.vt, charge=s.charge, CFL=CFL) for s in lin]
    return [ConsSpecies(N, nx; V=s.V, vt=s.vt, charge=s.charge, CFL=CFL) for s in lin]
end

log_mode1(sys::System) = (efield!(sys, sys.U); forward!(sys.grid, sys.E); log(sys.grid.c[2]))

"""Run from the continuum eigenmode closest to `target` and fit ω from the complex E_k(t).
Returns (ω_exact, ω_measured)."""
function eigenmode_frequency(form::Symbol, lin::Vector{LinSpecies}, k, nx, t_end; target, amp=1e-6,
                             field=:electron, CFL=form === :weno ? 3.0 : 0.1)
    ωs, vecs = dispersion(lin, k; field=field)
    j = argmin(abs.(ωs .- target))
    g = Grid(nx, 2pi / k)
    sys = System(g, scheme_species(form, lin, nx, CFL), eigenmode_state(form, lin, vecs[:, j], g, k, amp); field=field)
    stepper = form === :weno ? step_ssprk104! : step_rk4!
    t = 0.0
    ts, logE = [t], [log_mode1(sys)]
    while t < t_end
        dt = min(compute_dt(sys), t_end - t)
        stepper(sys, dt)
        t += dt
        push!(ts, t)
        push!(logE, log_mode1(sys))
    end
    ph = [imag(logE[1])]
    for m in 2:length(logE)
        d = imag(logE[m]) - imag(logE[m-1])
        push!(ph, ph[end] + d - 2pi * round(d / 2pi))
    end
    X = hcat(ones(length(ts)), ts)
    return ωs[j], -(X \ ph)[2] + im * (X \ real.(logE))[2]
end
