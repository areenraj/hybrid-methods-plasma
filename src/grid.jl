"""Uniform periodic grid with preallocated real FFTs. Inverse transforms follow numpy's irfft:
the imaginary parts of the zero and Nyquist modes are dropped."""
struct Grid{PF,PB}
    nx::Int
    L::Float64
    dx::Float64
    x::Vector{Float64}
    k::Vector{Float64}
    pf::PF
    pb::PB
    c::Vector{ComplexF64}
    acc::Vector{ComplexF64}
    r::Vector{Float64}
    half::Vector{ComplexF64}      # e^{ik dx/2}: x_i -> face x_{i+1/2}, Nyquist dropped
end

function Grid(nx::Int, L::Real)
    dx = L / nx
    x = [i * dx for i in 0:nx-1]
    val = 1.0 / (nx * dx)
    k = [2pi * (j * val) for j in 0:nx÷2]          # numpy.fft.rfftfreq arithmetic, for bitwise parity
    r = zeros(nx)
    c = zeros(ComplexF64, nx ÷ 2 + 1)
    pf = plan_rfft(r; flags=FFTW.ESTIMATE)          # deterministic plan: bitwise-reproducible runs
    pb = plan_irfft(copy(c), nx; flags=FFTW.ESTIMATE)
    half = [cis(kj * dx / 2) for kj in k]
    iseven(nx) && (half[end] = 0)
    return Grid(nx, Float64(L), dx, x, k, pf, pb, c, zeros(ComplexF64, nx ÷ 2 + 1), r, half)
end

function forward!(g::Grid, f::AbstractVector{Float64})
    f === g.r || copyto!(g.r, f)     # FFTW plans need the alignment of g.r; column views may differ
    return mul!(g.c, g.pf, g.r)
end

"""out = irfft(spec); `spec` is overwritten (FFTW c2r)."""
function backward!(out::AbstractVector{Float64}, g::Grid, spec::Vector{ComplexF64})
    spec[1] = real(spec[1])
    iseven(g.nx) && (spec[end] = real(spec[end]))
    mul!(out, g.pb, spec)
    return out
end

"""g.acc += coef · (hilbert ? i sgn k : 1) · rfft(f)."""
function accumulate!(g::Grid, f, coef, hilbert::Bool)
    forward!(g, f)
    @inbounds for j in eachindex(g.acc)
        h = hilbert ? (j == 1 ? 0.0im : 1.0im) : 1.0 + 0.0im
        g.acc[j] += coef * h * g.c[j]
    end
end

function deriv!(out, g::Grid, f)
    forward!(g, f)
    @inbounds for j in eachindex(g.c)
        g.c[j] *= im * g.k[j]
    end
    return backward!(out, g, g.c)
end

"""dE/dx = background - n, periodic, mean(E) = 0."""
function poisson_e!(E, g::Grid, n; background=1.0)
    @inbounds for i in 1:g.nx
        g.r[i] = background - n[i]
    end
    m = sum(g.r) / g.nx
    g.r .-= m
    forward!(g, g.r)
    g.c[1] = 0
    @inbounds for j in 2:length(g.k)
        g.c[j] = g.c[j] / (im * g.k[j])
    end
    return backward!(E, g, g.c)
end

"""Boltzmann electrons (ion acoustic): E = -d/dx log(n / background)."""
function poisson_ion!(E, g::Grid, n; background=1.0)
    @inbounds for i in 1:g.nx
        g.r[i] = log(n[i] / background)
    end
    forward!(g, g.r)
    g.c[1] = 0
    @inbounds for j in 2:length(g.k)
        g.c[j] = -im * g.k[j] * g.c[j]
    end
    return backward!(E, g, g.c)
end
