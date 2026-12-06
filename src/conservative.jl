# Conservative second-order scheme. Species s evolves raw moments in its own frame, a_k = ∫ (v - V_s)^k f dv:
#   ∂t a_k + ∂x (a_{k+1} + V_s a_k) = q_s k E a_{k-1},   k = 0 … N-1.
# MUSCL (van Leer) + Rusanov with the legacy speed bound; W̃_N enters the face flux via an FFT half-cell shift.

struct ConsSpecies{N}
    V::Float64
    vt::Float64
    charge::Float64
    CFL::Float64
    rf::Float64
    pf::Float64
    cN::Float64
    terms::Vector{Tuple{Float64,Bool,Int,Bool}}
    slope::Matrix{Float64}
    F::Matrix{Float64}
    fields::Matrix{Float64}
    wface::Vector{Float64}
end

function ConsSpecies(N::Int, nx::Int; V, vt, charge=-1.0, CFL=0.1, rf=1e-10, pf=1e-10)
    N in 3:7 || throw(ArgumentError("N must be 3, 4, 5, 6 or 7"))
    return ConsSpecies{N}(V, vt, charge, CFL, rf, pf, hi_speed_coef(N), pade_terms(N, vt),
                          zeros(nx, N), zeros(nx, N), zeros(nx, 6), zeros(nx))
end

"""Local flux (W̃_N excluded) and speed bound of one raw frame state."""
@inline function flux_speed(sp::ConsSpecies{N}, a::SVector{N,Float64}) where {N}
    W, rho, w = raw_to_central(a, sp.rf)
    p = max(W[3], sp.pf)
    aN = central_to_raw_k(N, W, grad_part(Val(N), rho, p, W), w)
    V = sp.V
    F = SVector{N,Float64}(ntuple(j -> (j < N ? a[j+1] : aN) + V * a[j], Val(N)))
    return F, abs(V + w) + sp.cN * sqrt(p / rho)
end

function compute_dt(sp::ConsSpecies{N}, A, g::Grid) where {N}
    s = 0.0
    @inbounds for i in 1:g.nx
        W, rho, w = raw_to_central(row(Val(N), A, i), sp.rf)
        s = max(s, abs(sp.V + w) + sp.cN * sqrt(max(W[3], sp.pf) / rho))
    end
    return sp.CFL * g.dx / max(s, 1e-14)
end

"""sp.wface[i] = W̃_N at the face x_{i+1/2}."""
function closure_faces!(sp::ConsSpecies{N}, g::Grid, A) where {N}
    @inbounds for i in 1:g.nx
        W, rho, w = raw_to_central(row(Val(N), A, i), sp.rf)
        fill_fields!(sp.fields, i, W, rho, sp.V + w, Val(N))
    end
    pade_spectrum!(g, sp.fields, sp.terms, sum(view(A, :, 1)) / g.nx)
    @inbounds for j in eachindex(g.acc)
        g.c[j] = g.acc[j] * g.half[j]
    end
    return backward!(sp.wface, g, g.c)
end

function rhs!(dA, sp::ConsSpecies{N}, g::Grid, A, E) where {N}
    nx = g.nx
    S, F = sp.slope, sp.F
    vanleer_slopes!(S, A, nx, N)
    closure_faces!(sp, g, A)
    @inbounds for i in 1:nx
        ip = i == nx ? 1 : i + 1
        UL = SVector{N,Float64}(ntuple(l -> A[i, l] + 0.5 * S[i, l], Val(N)))
        UR = SVector{N,Float64}(ntuple(l -> A[ip, l] - 0.5 * S[ip, l], Val(N)))
        FL, sL = flux_speed(sp, UL)
        FR, sR = flux_speed(sp, UR)
        α = max(sL, sR)
        for l in 1:N
            F[i, l] = 0.5 * (FL[l] + FR[l]) - 0.5 * α * (UR[l] - UL[l])
        end
        F[i, N] += sp.wface[i]
    end
    q = sp.charge
    @inbounds for l in 1:N, i in 1:nx
        im1 = i == 1 ? nx : i - 1
        dA[i, l] = -(F[i, l] - F[im1, l]) / g.dx + (l > 1 ? q * (l - 1) * E[i] * A[i, l-1] : 0.0)
    end
    return dA
end
