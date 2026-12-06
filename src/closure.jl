# The Landau closure W_N = W_N^Grad + W̃_N (Padé, frozen T0) and the moment conversions shared by all solvers.

const BINOM = [Float64(binomial(n, j)) for n in 0:8, j in 0:8]
@inline binom(n, j) = @inbounds BINOM[n+1, j+1]

@inline row(::Val{N}, M, i) where {N} = SVector{N,Float64}(ntuple(l -> @inbounds(M[i, l]), Val(N)))

@inline function grad_part(::Val{N}, rho, p, w) where {N}
    T = p / rho
    N == 3 && return zero(T)
    N == 4 && return 3.0 * p * T
    N == 5 && return 10.0 * T * w[4]
    N == 6 && return 15.0 * T * w[5] - 30.0 * p^3 / rho^2
    return 21.0 * T * w[6] - 105.0 * T^2 * w[4]
end

# Padé fields, by column: T, u, q, r̃ = r - 3p²/ρ, X5, X̃6 = X6 - 15p³/ρ²
const FIELD_T, FIELD_U, FIELD_Q, FIELD_RT, FIELD_X5, FIELD_X6T = 1, 2, 3, 4, 5, 6

"""W̃_N (fv_core._hi_closure) as terms (coefficient, × n0, field column, Hilbert)."""
function pade_terms(N::Int, vt::Real)
    vth, T0 = sqrt(2.0) * vt, vt^2
    N == 3 && return [(-R32_T * vth, true, FIELD_T, true)]
    N == 4 && return [(-R43_D1 * vth, false, FIELD_Q, true),
                      (R43_beta1 * vth^2, true, FIELD_T, false)]
    N == 5 && return [(-R53_Ar * vth, false, FIELD_RT, true),
                      (-(R53_Aq * vth^2 + 10.0 * T0), false, FIELD_Q, false),
                      (-R53_AT * vth^3, true, FIELD_T, true),
                      (-R53_Au * vth^2 * T0, true, FIELD_U, false)]
    N == 6 && return [(-R64_e5 * vth, false, FIELD_X5, true),
                      (R64_er * vth^2 - 15.0 * T0, false, FIELD_RT, false),
                      (-R64_eq * vth^3, false, FIELD_Q, true),
                      (-R64_eT * vth^4, true, FIELD_T, false),
                      (-R64_eu * vth^3 * T0, true, FIELD_U, true)]
    N == 7 && return [(R75_a6 * vth, false, FIELD_X6T, true),
                      (-(R75_b5 * vth^2 + 21.0 * T0), false, FIELD_X5, false),
                      (-R75_br * vth^3, false, FIELD_RT, true),
                      (-(R75_bq * vth^4 - 150.0 * T0^2), false, FIELD_Q, false),
                      (R75_bT * vth^5, true, FIELD_T, true),
                      (-R75_bu * vth^4 * T0, true, FIELD_U, false)]
    throw(ArgumentError("N must be 3, 4, 5, 6 or 7"))
end

"""Padé field at one point. W: central moments (W[l+1] = W_l), u: lab velocity."""
@inline function field_value(col, W, u, rho)
    p = W[3]
    col == FIELD_T && return p / rho
    col == FIELD_U && return u
    col == FIELD_Q && return W[4]
    col == FIELD_RT && return W[5] - 3.0 * p^2 / rho
    col == FIELD_X5 && return W[6]
    return W[7] - 15.0 * p^3 / rho^2
end

"""Gradient of a Padé field w.r.t. y = (n, u, W_2, …, W_{N-1}) at a Maxwellian (n0, T)."""
function closure_field_grad(col, N, n0, T)
    e(j) = [i == j ? 1.0 : 0.0 for i in 1:N]
    col == FIELD_T && return (e(3) .- T .* e(1)) ./ n0
    col == FIELD_U && return e(2)
    col == FIELD_Q && return e(4)
    col == FIELD_RT && return e(5) .- 6T .* e(3) .+ 3T^2 .* e(1)
    col == FIELD_X5 && return e(6)
    return e(7) .- 45T^2 .* e(3) .+ 30T^3 .* e(1)
end

"""Fd[i, :] = Padé fields of the state (W, ρ, u); N-1 columns are used."""
@inline function fill_fields!(Fd, i, W, rho, u, ::Val{N}) where {N}
    for col in 1:N-1
        @inbounds Fd[i, col] = field_value(col, W, u, rho)
    end
end

"""g.acc = spectrum of W̃_N from the field columns of Fd (k = 0 removed)."""
function pade_spectrum!(g::Grid, Fd, terms, n0)
    fill!(g.acc, 0)
    for (c, byn0, col, hil) in terms
        accumulate!(g, view(Fd, :, col), byn0 ? c * n0 : c, hil)
    end
    g.acc[1] = 0
end

"""Central moment W_k = Σ_j C(k,j) a_j (-w)^{k-j} of raw frame moments a; generic in the number type."""
@inline function central_k(a, w, k)
    k == 1 && return zero(w)
    s = zero(w)
    mw = one(w)
    for j in k:-1:0
        s += binom(k, j) * a[j+1] * mw
        mw *= -w
    end
    return s
end

"""(W_0..W_{N-1}, ρ, w) of raw frame moments a, with ρ floored at rf and w = a_1/ρ."""
@inline function raw_to_central(a::SVector{N,Float64}, rf) where {N}
    rho = max(a[1], rf)
    w = a[2] / rho
    W = SVector{N,Float64}(ntuple(kk -> kk == 1 ? a[1] : central_k(a, w, kk - 1), Val(N)))
    return W, rho, w
end

"""Raw frame moment a_k = Σ_j C(k,j) W_j w^{k-j} (W_1 = 0); W[j+1] = W_j for j < k."""
@inline function central_to_raw_k(k, W, Wk, w)
    s = Wk
    wp = w
    for j in k-1:-1:0
        j != 1 && (s += binom(k, j) * W[j+1] * wp)
        wp *= w
    end
    return s
end

"""Maxwellian in species-frame raw moments (nx × N): density ρ, lab velocity u, pressure p, frame velocity V."""
function maxwellian_raw(N, rho, u, p, V)
    out = zeros(length(rho), N)
    for i in eachindex(rho)
        W = (rho[i], 0.0, p[i], 0.0, 3p[i]^2 / rho[i], 0.0, 15p[i]^3 / rho[i]^2)
        w = u[i] - V
        for k in 0:N-1
            out[i, k+1] = k == 0 ? W[1] : k == 1 ? rho[i] * w : central_to_raw_k(k, W, W[k+1], w)
        end
    end
    return out
end

function vanleer_slopes!(S, U, nx, N)
    @inbounds for l in 1:N, i in 1:nx
        a = U[i, l] - U[i == 1 ? nx : i - 1, l]
        b = U[i == nx ? 1 : i + 1, l] - U[i, l]
        ab = a * b
        s = a + b
        S[i, l] = ab > 0 ? 2.0 * ab / (s != 0.0 ? s : 1.0) : 0.0
    end
end
