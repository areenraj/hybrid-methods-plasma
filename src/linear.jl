# Exact linear theory of the continuum N-moment Landau-fluid model.
# Per species, y = (δn, δu, δW_2, …, δW_{N-1}) of the e^{ikx} mode, k > 0, Hilbert transform → i.

struct LinSpecies
    N::Int
    n0::Float64
    T::Float64      # equilibrium temperature p0/n0
    V::Float64      # drift velocity
    vt::Float64     # closure thermal speed √T0
    charge::Float64
end

eq_moments(s::LinSpecies) = [s.n0, 0.0, s.n0 * s.T, 0.0, 3s.n0 * s.T^2, 0.0, 15s.n0 * s.T^3, 0.0]

"""J with δW_N = J ⋅ y: Grad part by complex step, plus the Padé terms."""
function closure_row(s::LinSpecies)
    N, h = s.N, 1e-30
    y0 = ComplexF64.(eq_moments(s)[1:N])
    J = zeros(ComplexF64, N)
    for j in 1:N
        y = copy(y0)
        y[j] += im * h
        J[j] = imag(grad_part(Val(N), y[1], y[3], y)) / h
    end
    for (c, byn0, col, hil) in pade_terms(N, s.vt)
        J .+= (byn0 ? c * s.n0 : c) * (hil ? im : 1.0) .* closure_field_grad(col, N, s.n0, s.T)
    end
    return J
end

"""dy/dt = M y + b δE."""
function species_operator(s::LinSpecies, k)
    N, n0, V = s.N, s.n0, s.V
    W0 = eq_moments(s)
    J = closure_row(s)
    e(j) = [i == j ? 1.0 + 0im : 0.0im for i in 1:N]
    M = zeros(ComplexF64, N, N)
    M[1, :] = -im * k * (V * e(1) + n0 * e(2))
    M[2, :] = -im * k * (V * e(2) + e(3) / n0)
    for l in 2:N-1
        next = l < N - 1 ? e(l + 2) : J
        M[l+1, :] = -im * k * (V * e(l + 1) + (l + 1) * W0[l+1] * e(2) + next - l * W0[l] / n0 * e(3))
    end
    b = zeros(ComplexF64, N)
    b[2] = s.charge
    return M, b
end

"""Operator of mode k; field = :electron (ik δE = Σ q δn) or :boltzmann (δE = -ik Σ δn / n_bg)."""
function linear_operator(species::Vector{LinSpecies}, k; field=:electron, background=1.0)
    N = species[1].N
    S = length(species)
    L = zeros(ComplexF64, N * S, N * S)
    dE = zeros(ComplexF64, N * S)
    for (s, sp) in enumerate(species)
        dE[N*(s-1)+1] = field === :electron ? sp.charge / (im * k) : -im * k / background
    end
    for (s, sp) in enumerate(species)
        M, b = species_operator(sp, k)
        r = N*(s-1)+1:N*s
        L[r, r] .= M
        L[r, :] .+= b * transpose(dE)
    end
    return L
end

"""Eigenvalues ω (fields ∝ e^{-iωt}) and eigenvectors."""
function dispersion(species, k; kw...)
    F = eigen(linear_operator(species, k; kw...))
    return im .* F.values, F.vectors
end
