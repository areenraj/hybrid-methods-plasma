# The fv_core.py scheme for the N = 3 … 7 moment models, operation for operation (regression reference).
# U is nx × N with U[:, l+1] = central moment W_l, except U[:, 2] = ρu.

# fv_core's speed bound for N = 4 (_max_wave_speed_4m, γ = 3)
const HP4_SQRT_DISC = sqrt(201.0)
const HP4_LAM0 = sqrt((15.0 + HP4_SQRT_DISC) / 2.0)

struct LegacySpecies{N}
    vt::Float64
    charge::Float64
    CFL::Float64
    rf::Float64
    pf::Float64
    cN::Float64
    slope::Matrix{Float64}
    F::Matrix{Float64}
    u::Vector{Float64}
    rhos::Vector{Float64}
    dudx::Vector{Float64}
    dpdx::Vector{Float64}
    f1::Vector{Float64}
    f2::Vector{Float64}
    dw::Vector{Float64}
end

function LegacySpecies(N::Int, nx::Int; vt, charge=-1.0, CFL=0.1, rf=1e-10, pf=1e-10)
    N in 3:7 || throw(ArgumentError("N must be 3, 4, 5, 6 or 7"))
    z() = zeros(nx)
    return LegacySpecies{N}(vt, charge, CFL, rf, pf, N == 4 ? HP4_LAM0 : hi_speed_coef(N), zeros(nx, N), zeros(nx, N),
                            z(), z(), z(), z(), z(), z(), z())
end

@inline function speed(sp::LegacySpecies{N}, rho, u, p, w) where {N}
    T = p / max(rho, sp.rf)
    s = abs(u) + sp.cN * sqrt(T)
    return N == 4 ? s + abs(w[4] / max(rho, sp.rf)) / (T * HP4_SQRT_DISC) : s
end

"""Maxwellian (ρ, ρu, p, 0, 3p²/ρ, 0, 15p³/ρ²)[1:N] as an nx × N matrix."""
function maxwellian_state(N, rho, m, p)
    cols = (rho, m, p, zero(rho), 3 .* p .^ 2 ./ rho, zero(rho), 15 .* p .^ 3 ./ rho .^ 2)
    return hcat(cols[1:N]...)
end

@inline function flux_speed(sp::LegacySpecies{N}, w::SVector{N,Float64}) where {N}
    rho = max(w[1], sp.rf)
    p = max(w[3], sp.pf)
    u = w[2] / rho
    m = rho * u
    WN = grad_part(Val(N), rho, p, w)
    F = SVector{N,Float64}(ntuple(Val(N)) do j
        j == 1 ? m :
        j == 2 ? m * u + p :
        u * w[j] + (j < N ? w[j+1] : WN)
    end)
    return F, speed(sp, rho, u, p, w)
end

function compute_dt(sp::LegacySpecies{N}, U, g::Grid) where {N}
    s = 0.0
    @inbounds for i in 1:g.nx
        w = row(Val(N), U, i)
        rho = max(w[1], sp.rf)
        p = max(w[3], sp.pf)
        s = max(s, speed(sp, rho, w[2] / rho, p, w))
    end
    return sp.CFL * g.dx / max(s, 1e-14)
end

function rhs!(dU, sp::LegacySpecies{N}, g::Grid, U, E) where {N}
    nx = g.nx
    S, F = sp.slope, sp.F
    vanleer_slopes!(S, U, nx, N)
    @inbounds for i in 1:nx
        ip = i == nx ? 1 : i + 1
        UL = SVector{N,Float64}(ntuple(l -> U[i, l] + 0.5 * S[i, l], Val(N)))
        UR = SVector{N,Float64}(ntuple(l -> U[ip, l] - 0.5 * S[ip, l], Val(N)))
        FL, sL = flux_speed(sp, UL)
        FR, sR = flux_speed(sp, UR)
        a = max(sL, sR)
        for l in 1:N
            F[i, l] = 0.5 * (FL[l] + FR[l]) - 0.5 * a * (UR[l] - UL[l])
        end
    end
    @inbounds for l in 1:N, i in 1:nx
        dU[i, l] = -(F[i, l] - F[i == 1 ? nx : i - 1, l]) / g.dx
    end
    @inbounds for i in 1:nx
        dU[i, 2] += sp.charge * U[i, 1] * E[i]
        sp.rhos[i] = max(U[i, 1], sp.rf)
        sp.u[i] = U[i, 2] / sp.rhos[i]
    end
    deriv!(sp.dudx, g, sp.u)
    deriv!(sp.dpdx, g, view(U, :, 3))
    @inbounds for l in 2:N-1, i in 1:nx
        dU[i, l+1] += -l * U[i, l+1] * sp.dudx[i]
        l >= 3 && (dU[i, l+1] += l * (U[i, l] / sp.rhos[i]) * sp.dpdx[i])
    end
    closure_derivative!(sp, g, U)
    @inbounds for i in 1:nx
        dU[i, N] -= sp.dw[i]
    end
    return dU
end

"""sp.dw = ∂x W̃_N, written out term by term as in fv_core (_hp_heatflux, _r4hp_r, _hi_closure; keeps their rounding)."""
function closure_derivative!(sp::LegacySpecies{N}, g::Grid, U) where {N}
    nx = g.nx
    vth = sqrt(2.0) * sp.vt
    T0 = sp.vt^2
    n0 = sum(view(U, :, 1)) / nx
    rho, T, rt = sp.rhos, sp.f1, sp.f2
    @inbounds for i in 1:nx
        p = U[i, 3]
        T[i] = p / rho[i]
        N >= 5 && (rt[i] = U[i, 5] - 3.0 * p^2 / rho[i])
    end
    fill!(g.acc, 0)
    if N == 3
        accumulate!(g, T, -2.0 * sqrt(2.0 / pi) * n0 * sp.vt, true)
    elseif N == 4
        accumulate!(g, view(U, :, 4), -R43_D1 * sqrt(2.0) * sp.vt, true)
        accumulate!(g, T, 2.0 * R43_beta1 * n0 * sp.vt^2, false)
    elseif N == 5
        accumulate!(g, rt, -R53_Ar * vth, true)
        accumulate!(g, view(U, :, 4), -(R53_Aq * vth^2 + 10.0 * T0), false)
        accumulate!(g, T, -R53_AT * vth^3 * n0, true)
        accumulate!(g, sp.u, -R53_Au * vth^2 * n0 * T0, false)
    elseif N == 6
        accumulate!(g, view(U, :, 6), -R64_e5 * vth, true)
        accumulate!(g, rt, R64_er * vth^2 - 15.0 * T0, false)
        accumulate!(g, view(U, :, 4), -R64_eq * vth^3, true)
        accumulate!(g, T, -R64_eT * vth^4 * n0, false)
        accumulate!(g, sp.u, -R64_eu * vth^3 * n0 * T0, true)
    else
        X6t = sp.dw
        @inbounds for i in 1:nx
            X6t[i] = U[i, 7] - 15.0 * U[i, 3]^3 / rho[i]^2
        end
        accumulate!(g, X6t, R75_a6 * vth, true)
        accumulate!(g, view(U, :, 6), -(R75_b5 * vth^2 + 21.0 * T0), false)
        accumulate!(g, rt, -R75_br * vth^3, true)
        accumulate!(g, view(U, :, 4), -(R75_bq * vth^4 - 150.0 * T0^2), false)
        accumulate!(g, T, R75_bT * vth^5 * n0, true)
        accumulate!(g, sp.u, -R75_bu * vth^4 * n0 * T0, false)
    end
    g.acc[1] = 0
    @inbounds for j in eachindex(g.acc)
        g.c[j] = im * g.k[j] * g.acc[j]
    end
    return backward!(sp.dw, g, g.c)
end
