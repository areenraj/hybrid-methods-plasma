# Conservative finite-difference WENO5-Z (Shu–Osher) on point values of the species-frame raw moments.
# Local Lax–Friedrichs splitting; speeds = spectral radius of the local flux Jacobian (companion matrix of
# Grad + non-Hilbert Padé terms), frozen over a step. MOOD recomputes non-realizable cells with first-order
# fluxes; a last-resort shrink toward the local Maxwellian keeps ρ, ρu and p.

const STAT_MOOD, STAT_SHRINK, STAT_FALLBACK, STAT_UNRECOVERABLE = 1, 2, 3, 4

struct WenoSpecies{N}
    V::Float64
    vt::Float64
    charge::Float64
    CFL::Float64
    rf::Float64
    terms::Vector{Tuple{Float64,Bool,Int,Bool}}
    F::Matrix{Float64}          # point flux, incl. W̃_N
    Fh::Matrix{Float64}         # face flux, row i = face i+1/2
    S::Matrix{Float64}          # point source
    a::Vector{Float64}          # point speed (lab frame)
    fields::Matrix{Float64}
    wt::Vector{Float64}
    bad::Vector{Bool}
    speeds_valid::Base.RefValue{Bool}
    stats::Vector{Int}          # indexed by STAT_*
end

function WenoSpecies(N::Int, nx::Int; V, vt, charge=-1.0, CFL=3.0, rf=1e-10)
    N in 3:7 || throw(ArgumentError("N must be 3, 4, 5, 6 or 7"))
    return WenoSpecies{N}(V, vt, charge, CFL, rf, pade_terms(N, vt), zeros(nx, N), zeros(nx, N), zeros(nx, N),
                          zeros(nx), zeros(nx, 6), zeros(nx), fill(false, nx), Ref(false), zeros(Int, 4))
end

# ---------------------------------------------------------------- wave speeds

"""a_N of the local closure (Grad + non-Hilbert Padé terms); generic so it can be complex-stepped."""
@inline function aN_local(sp::WenoSpecies{N}, a::SVector{N,T}, n0) where {N,T}
    rho = a[1]
    w = a[2] / rho
    W = SVector{N,T}(ntuple(kk -> kk == 1 ? a[1] : central_k(a, w, kk - 1), Val(N)))
    WN = grad_part(Val(N), rho, W[3], W)
    for (c, byn0, col, hil) in sp.terms
        if !hil
            WN += (byn0 ? c * n0 : c) * field_value(col, W, sp.V + w, rho)
        end
    end
    return central_to_raw_k(N, W, WN, w)
end

"""Newton for a root of λ^N - Σ c_j λ^j from x."""
@inline function newton_root(c::SVector{N,Float64}, x) where {N}
    for _ in 1:60
        p, dp = 1.0, 0.0
        for j in N-1:-1:0
            dp = dp * x + p
            p = p * x - c[j+1]
        end
        dp == 0 && return x, false
        dx = p / dp
        x -= dx
        abs(dx) <= 1e-12 * (1 + abs(x)) && return x, true
    end
    return x, false
end

"""Lab-frame spectral radius of the local flux Jacobian, and whether Newton converged (else Fujiwara bound)."""
@inline function local_speed(sp::WenoSpecies{N}, a::SVector{N,Float64}, n0) where {N}
    h = 1e-30
    c = SVector{N,Float64}(ntuple(Val(N)) do j
        ap = SVector{N,ComplexF64}(ntuple(m -> ComplexF64(a[m], m == j ? h : 0.0), Val(N)))
        imag(aN_local(sp, ap, n0)) / h
    end)
    B = 1 + maximum(abs, c)
    hi, ok1 = newton_root(c, B)
    lo, ok2 = newton_root(c, -B)
    if ok1 && ok2 && lo <= hi
        return max(abs(sp.V + hi), abs(sp.V + lo)), true
    end
    fj = 2 * maximum(abs(c[j+1])^(1 / (N - j)) for j in 0:N-1)
    return abs(sp.V) + fj, false
end

"""sp.a = point speeds of state A; returns their maximum."""
function update_speeds!(sp::WenoSpecies{N}, A, g::Grid) where {N}
    n0 = sum(view(A, :, 1)) / g.nx
    s = 0.0
    @inbounds for i in 1:g.nx
        v, ok = local_speed(sp, row(Val(N), A, i), n0)
        ok || (sp.stats[STAT_FALLBACK] += 1)
        sp.a[i] = v
        s = max(s, v)
    end
    sp.speeds_valid[] = true
    return s
end

compute_dt(sp::WenoSpecies, A, g::Grid) = sp.CFL * g.dx / max(update_speeds!(sp, A, g), 1e-14)

# ---------------------------------------------------------------- spatial operator

@inline function weno5z(v1, v2, v3, v4, v5)
    q0 = (2v1 - 7v2 + 11v3) / 6
    q1 = (-v2 + 5v3 + 2v4) / 6
    q2 = (2v3 + 5v4 - v5) / 6
    b0 = 13 / 12 * (v1 - 2v2 + v3)^2 + 0.25 * (v1 - 4v2 + 3v3)^2
    b1 = 13 / 12 * (v2 - 2v3 + v4)^2 + 0.25 * (v2 - v4)^2
    b2 = 13 / 12 * (v3 - 2v4 + v5)^2 + 0.25 * (3v3 - 4v4 + v5)^2
    τ = abs(b0 - b2)
    a0 = 0.1 * (1 + (τ / (b0 + 1e-40))^2)
    a1 = 0.6 * (1 + (τ / (b1 + 1e-40))^2)
    a2 = 0.3 * (1 + (τ / (b2 + 1e-40))^2)
    return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2)
end

"""Point fluxes (local closure + W̃_N via FFT) and sources."""
function point_fluxes!(sp::WenoSpecies{N}, g::Grid, A, E) where {N}
    V, q = sp.V, sp.charge
    @inbounds for i in 1:g.nx
        a = row(Val(N), A, i)
        W, rho, w = raw_to_central(a, sp.rf)
        aN = central_to_raw_k(N, W, grad_part(Val(N), rho, W[3], W), w)
        for l in 1:N
            sp.F[i, l] = (l < N ? a[l+1] : aN) + V * a[l]
            sp.S[i, l] = l > 1 ? q * (l - 1) * E[i] * a[l-1] : 0.0
        end
        fill_fields!(sp.fields, i, W, rho, V + w, Val(N))
    end
    pade_spectrum!(g, sp.fields, sp.terms, sum(view(A, :, 1)) / g.nx)
    copyto!(g.c, g.acc)
    backward!(sp.wt, g, g.c)
    @inbounds for i in 1:g.nx
        sp.F[i, N] += sp.wt[i]
    end
end

"""Face flux at x_{i+1/2}: WENO5-Z of the split fluxes ½(F ± αU), α = max speed over the stencil."""
function weno_faces!(Fh, F, A, a, nx, ::Val{N}) where {N}
    @inbounds for i in 1:nx
        j1, j2, j3, j4, j5, j6 = mod1(i - 2, nx), mod1(i - 1, nx), i, mod1(i + 1, nx), mod1(i + 2, nx), mod1(i + 3, nx)
        α = max(a[j1], a[j2], a[j3], a[j4], a[j5], a[j6])
        for l in 1:N
            p1 = 0.5 * (F[j1, l] + α * A[j1, l]); m2 = 0.5 * (F[j2, l] - α * A[j2, l])
            p2 = 0.5 * (F[j2, l] + α * A[j2, l]); m3 = 0.5 * (F[j3, l] - α * A[j3, l])
            p3 = 0.5 * (F[j3, l] + α * A[j3, l]); m4 = 0.5 * (F[j4, l] - α * A[j4, l])
            p4 = 0.5 * (F[j4, l] + α * A[j4, l]); m5 = 0.5 * (F[j5, l] - α * A[j5, l])
            p5 = 0.5 * (F[j5, l] + α * A[j5, l]); m6 = 0.5 * (F[j6, l] - α * A[j6, l])
            Fh[i, l] = weno5z(p1, p2, p3, p4, p5) + weno5z(m6, m5, m4, m3, m2)
        end
    end
end

"""Uses the speeds of the current step (update_speeds!), refreshed by compute_dt or step_ssprk104!."""
function rhs!(dA, sp::WenoSpecies{N}, g::Grid, A, E) where {N}
    nx = g.nx
    point_fluxes!(sp, g, A, E)
    weno_faces!(sp.Fh, sp.F, A, sp.a, nx, Val(N))
    @inbounds for l in 1:N, i in 1:nx
        dA[i, l] = -(sp.Fh[i, l] - sp.Fh[i == 1 ? nx : i - 1, l]) / g.dx + sp.S[i, l]
    end
    return dA
end

# ---------------------------------------------------------------- realizability

"""ρ > 0, T > 0 and the Hankel matrix of the standardised central moments positive definite."""
@inline function realizable(a::SVector{N,Float64}) where {N}
    (isfinite(a[1]) && a[1] > 0) || return false
    W, rho, w = raw_to_central(a, 0.0)
    T = W[3] / rho
    (isfinite(T) && T > 0) || return false
    isT = 1 / sqrt(T)
    return hankel_pd(SVector{N,Float64}(ntuple(l -> W[l] / rho * isT^(l - 1), Val(N))))
end

"""Cholesky pivots of H_ij = s_{i+j} (2×2 for N = 3, 4; 3×3 for N = 5, 6; 4×4 for N = 7) all > 1e-12."""
@inline function hankel_pd(s::SVector{N,Float64}) where {N}
    tol = 1e-12
    d1 = s[1]
    (isfinite(d1) && d1 > tol) || return false
    l11 = sqrt(d1)
    l21, l31 = s[2] / l11, s[3] / l11
    d2 = s[3] - l21^2
    (isfinite(d2) && d2 > tol) || return false
    N < 5 && return true
    l22 = sqrt(d2)
    l32 = (s[4] - l31 * l21) / l22
    d3 = s[5] - l31^2 - l32^2
    (isfinite(d3) && d3 > tol) || return false
    N < 7 && return true
    l33 = sqrt(d3)
    l41 = s[4] / l11
    l42 = (s[5] - l41 * l21) / l22
    l43 = (s[6] - l41 * l31 - l42 * l32) / l33
    d4 = s[7] - l41^2 - l42^2 - l43^2
    return isfinite(d4) && d4 > tol
end

"""Shrink W_{l≥3} of row i toward the Maxwellian with the same ρ, u, p. False if ρ or p is not positive."""
function shrink_row!(A, i, ::Val{N}) where {N}
    a = row(Val(N), A, i)
    W, rho, w = raw_to_central(a, 0.0)
    (a[1] > 0 && W[3] > 0) || return false
    p = W[3]
    M = (rho, 0.0, p, 0.0, 3p^2 / rho, 0.0, 15p^3 / rho^2)
    θ = 1.0
    for _ in 1:40
        θ *= 0.5
        Wn = SVector{N,Float64}(ntuple(l -> l <= 3 ? W[l] : M[l] + θ * (W[l] - M[l]), Val(N)))
        an = SVector{N,Float64}(ntuple(l -> l <= 2 ? a[l] : central_to_raw_k(l - 1, Wn, Wn[l], w), Val(N)))
        if realizable(an)
            for l in 1:N
                A[i, l] = an[l]
            end
            return true
        end
    end
    return false
end

function flag_bad!(sp::WenoSpecies{N}, dst, nx) where {N}
    any_bad = false
    @inbounds for i in 1:nx
        b = !realizable(row(Val(N), dst, i))
        sp.bad[i] = b
        any_bad |= b
    end
    return any_bad
end

"""After dst = src + h L(src): recompute non-realizable cells with first-order fluxes (≤ 3 passes), then shrink."""
function mood!(sp::WenoSpecies{N}, g::Grid, dst, src, h) where {N}
    nx = g.nx
    flag_bad!(sp, dst, nx) || return
    for _ in 1:3
        @inbounds for i in 1:nx
            sp.bad[i] || continue
            sp.stats[STAT_MOOD] += 1
            for f in (mod1(i - 1, nx), i)                  # faces i-1/2 and i+1/2
                fr = mod1(f + 1, nx)
                α = max(sp.a[f], sp.a[fr])
                for l in 1:N
                    sp.Fh[f, l] = 0.5 * (sp.F[f, l] + sp.F[fr, l]) - 0.5 * α * (src[fr, l] - src[f, l])
                end
            end
        end
        @inbounds for i in 1:nx
            im1, ip1 = mod1(i - 1, nx), mod1(i + 1, nx)
            sp.bad[i] || sp.bad[im1] || sp.bad[ip1] || continue
            for l in 1:N
                dst[i, l] = src[i, l] + h * (-(sp.Fh[i, l] - sp.Fh[im1, l]) / g.dx + sp.S[i, l])
            end
        end
        flag_bad!(sp, dst, nx) || return
    end
    @inbounds for i in 1:nx
        sp.bad[i] || continue
        sp.stats[shrink_row!(dst, i, Val(N)) ? STAT_SHRINK : STAT_UNRECOVERABLE] += 1
    end
end

mood!(sp, g, dst, src, h) = nothing

# ---------------------------------------------------------------- time stepping

"""dst = src + h L(src) for every species, then MOOD where implemented. Uses sys.k[3] as scratch."""
function fe_step!(sys::System, dst, src, h)
    E = efield!(sys, src)
    buf = sys.k[3]
    for (s, sp) in enumerate(sys.species)
        rhs!(buf[s], sp, sys.grid, src[s], E)
        @. dst[s] = src[s] + h * buf[s]
        mood!(sp, sys.grid, dst[s], src[s], h)
    end
end

"""Ketcheson's SSPRK(10,4): every stage is a forward-Euler step, every combination is convex."""
function step_ssprk104!(sys::System, dt)
    U, q1, q2, t = sys.U, sys.tmp, sys.k[1], sys.k[2]
    for (sp, A) in zip(sys.species, U)
        sp isa WenoSpecies && !sp.speeds_valid[] && update_speeds!(sp, A, sys.grid)
    end
    foreach(copyto!, q1, U)
    foreach(copyto!, q2, U)
    for _ in 1:5
        fe_step!(sys, t, q1, dt / 6)
        foreach(copyto!, q1, t)
    end
    for s in eachindex(U)
        @. q2[s] = q2[s] / 25 + 9 / 25 * q1[s]
        @. q1[s] = 15 * q2[s] - 5 * q1[s]
    end
    for _ in 1:4
        fe_step!(sys, t, q1, dt / 6)
        foreach(copyto!, q1, t)
    end
    fe_step!(sys, t, q1, dt / 6)
    for s in eachindex(U)
        @. U[s] = q2[s] + 3 / 5 * t[s]
    end
    for sp in sys.species
        sp isa WenoSpecies && (sp.speeds_valid[] = false)
    end
    return sys
end

"""Total momentum Σ_s ∫ (a_1 + V a_0) dx and lab-frame energy Σ_s ½∫ (a_2 + 2V a_1 + V² a_0) dx + ½∫ E² dx."""
function invariants(sys::System{<:Union{ConsSpecies,WenoSpecies}})
    g = sys.grid
    P, K = 0.0, 0.0
    for (sp, A) in zip(sys.species, sys.U)
        V = sp.V
        P += sum(view(A, :, 2) .+ V .* view(A, :, 1)) * g.dx
        K += 0.5 * sum(view(A, :, 3) .+ 2V .* view(A, :, 2) .+ V^2 .* view(A, :, 1)) * g.dx
    end
    E = efield!(sys, sys.U)
    return P, K + 0.5 * sum(abs2, E) * g.dx
end
