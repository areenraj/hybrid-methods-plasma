using LandauFluid, StaticArrays, Test
import LandauFluid: rhs!, compute_dt, efield!, hi_speed_coef, closure_derivative!, closure_faces!, raw_to_central,
                    central_to_raw_k, realizable, shrink_row!, local_speed, row

const REF = joinpath(@__DIR__, "..", "ref")
ref(case, name) = read_npy(joinpath(REF, case, name * ".npy"))

"""Max error per column, relative to that column's scale (floored at 1e-12 of the array's scale)."""
function relerr(a, b)
    big = maximum(abs, b)
    return maximum(maximum(abs, a[:, j] .- b[:, j]) / max(maximum(abs, b[:, j]), 1e-12 * big) for j in axes(b, 2))
end
relerr(a::AbstractVector, b::AbstractVector) = maximum(abs, a .- b) / max(maximum(abs, b), 1e-300)

"""RHS error per column, relative to the flux terms being differenced: column j (moment W_{j-1}) has flux
u W_{j-1} + W_j, with W_k ~ ρ (|u| + √T)^k k!!. Near-equilibrium columns are tiny remainders of these."""
function rhserr(a, b, U, dx)
    rho, umax = maximum(U[:, 1]), maximum(abs, U[:, 2] ./ U[:, 1])
    v = umax + sqrt(maximum(U[:, 3] ./ U[:, 1]))
    M(k) = rho * v^k * prod(k:-2:1; init=1)
    return maximum(axes(b, 2)) do j
        sc = (umax * M(j - 1) + M(j)) / dx
        maximum(abs, a[:, j] .- b[:, j]) / max(maximum(abs, b[:, j]), sc)
    end
end

function setup(case; nspecies)
    nx, L, vt, charge, CFL, N = ref(case, "params")
    g = Grid(Int(nx), L)
    sps = [LegacySpecies(Int(N), Int(nx); vt=vt, charge=charge, CFL=CFL) for _ in 1:nspecies]
    return g, sps, Int(N)
end

function check_state(case, g, sps, Us, suffix; field)
    sys = System(g, sps, Us; field=field)
    E = copy(efield!(sys, sys.U))
    names = length(Us) == 1 ? ["rhs"] : ["rhs1", "rhs2"]
    @test relerr(E, ref(case, "E_" * suffix)) < 1e-13
    for (s, nm) in enumerate(names)
        dU = similar(Us[s])
        rhs!(dU, sps[s], g, sys.U[s], E)
        @test rhserr(dU, ref(case, nm * "_" * suffix), Us[s], g.dx) < 1e-13
    end
    if isfile(joinpath(REF, case, "dt_" * suffix * ".npy"))
        @test isapprox(LandauFluid.compute_dt(sys), ref(case, "dt_" * suffix)[1]; rtol=1e-14)
    end
end

@testset "two-stream N = $N" for N in 3:7
    case = "twostream$N"
    g, sps, _ = setup(case; nspecies=2)
    @test isapprox(sps[1].cN, ref(case, "coef")[1]; rtol=1e-12)
    check_state(case, g, sps, [ref(case, "U1_0"), ref(case, "U2_0")], "0"; field=:electron)
    check_state(case, g, sps, [ref(case, "U1_p"), ref(case, "U2_p")], "p"; field=:electron)
    if isfile(joinpath(REF, case, "t.npy"))
        sys = System(g, sps, [ref(case, "U1_0"), ref(case, "U2_0")]; field=:electron)
        t, amp, _, _ = run!(sys; n_steps=300)
        @test relerr(t, ref(case, "t")) < 1e-12
        @test relerr(amp, ref(case, "amp")) < 1e-9
        @test relerr(sys.U[1], ref(case, "U1_n")) < 1e-9
        @test relerr(sys.U[2], ref(case, "U2_n")) < 1e-9
    end
end

@testset "$case" for (case, field) in (("landau7", :electron), ("ion7", :boltzmann))
    g, sps, _ = setup(case; nspecies=1)
    check_state(case, g, sps, [ref(case, "U_0")], "0"; field=field)
    check_state(case, g, sps, [ref(case, "U_p")], "p"; field=field)
    sys = System(g, sps, [ref(case, "U_0")]; field=field)
    t, amp, _, _ = run!(sys; n_steps=300)
    @test relerr(t, ref(case, "t")) < 1e-12
    @test relerr(amp, ref(case, "amp")) < 1e-9
    @test relerr(sys.U[1], ref(case, "U_n")) < 1e-9
end

# ---------------------------------------------------------------- conservative formulation

@testset "linear theory" begin
    ω, _ = dispersion([LinSpecies(7, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.5)
    @test isapprox(maximum(imag, ω), 0.23847953276476; rtol=1e-10)          # Python linear_twostream.py
    ω, _ = dispersion([LinSpecies(7, 1.0, 1.0, 0.0, 1.0, -1.0)], 0.5)
    @test minimum(abs.(ω .- (1.416120363121835 - 0.15221958897477372im))) < 1e-10
    for (N, γ) in ((5, -0.14771), (6, -0.14930))                                # docs/moment_closures.md §8.2
        ω, _ = dispersion([LinSpecies(N, 1.0, 1.0, 0.0, 1.0, -1.0)], 0.5)
        @test abs(imag(ω[argmin(abs.(ω .- (1.41 - 0.15im)))]) - γ) < 1e-5
    end
    for (N, err) in ((3, 0.39), (4, 0.27))                                       # docs/moment_closures.md §8.4
        ω, _ = dispersion([LinSpecies(N, 1.0, 1.0, 0.0, 1.0, -1.0)], 0.5)
        @test abs(imag(ω[argmin(abs.(ω .- (1.41 - 0.15im)))]) / -0.153359 - (1 - err)) < 0.01
    end
end

@testset "raw ↔ central" begin
    a = SVector(0.7, 0.13, 0.4, 0.05, 0.6, 0.11, 1.9)
    W, rho, w = raw_to_central(a, 1e-10)
    back = [k == 0 ? W[1] : k == 1 ? rho * w : central_to_raw_k(k, W, W[k+1], w) for k in 0:6]
    @test maximum(abs, back .- a) < 1e-14
end

@testset "Padé correction, conservative = legacy (N = $N)" for N in 3:7
    U = ref("twostream$N", "U1_p")
    nx = size(U, 1)
    g = Grid(nx, 4pi)
    leg = LegacySpecies(N, nx; vt=0.4)
    for i in 1:nx
        leg.rhos[i] = max(U[i, 1], 1e-10)
        leg.u[i] = U[i, 2] / leg.rhos[i]
    end
    closure_derivative!(leg, g, U)
    acc_leg = copy(g.acc)
    A = similar(U)
    for i in 1:nx
        w = U[i, 2] / U[i, 1] - 1.0
        Wc = [U[i, 1]; 0.0; U[i, 3:N]]
        A[i, :] = [k == 0 ? U[i, 1] : k == 1 ? U[i, 1] * w : central_to_raw_k(k, Wc, Wc[k+1], w) for k in 0:N-1]
    end
    closure_faces!(ConsSpecies(N, nx; V=1.0, vt=0.4), g, A)
    @test maximum(abs, g.acc .- acc_leg) / maximum(abs, acc_leg) < 1e-13
end

@testset "eigenmode convergence ($name)" for (name, lin, target) in (
        ("Langmuir 7M", [LinSpecies(7, 1.0, 1.0, 0.0, 1.0, -1.0)], 1.416 - 0.152im),
        ("two-stream 7M", [LinSpecies(7, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.2385im),
        ("two-stream 4M", [LinSpecies(4, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.244im),
        ("two-stream 3M", [LinSpecies(3, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.2606im))
    errs = map((64, 128)) do nx
        ωe, ωn = eigenmode_frequency(:conservative, lin, 0.5, nx, 10.0; target=target)
        abs(ωn - ωe) / abs(ωe)
    end
    @test errs[2] < 5e-4
    @test errs[1] / errs[2] > 4          # at least second order
end

@testset "momentum conservation" begin
    g = Grid(128, 4pi)
    rho = @. 0.5 * (1 + 1e-3 * cos(0.5 * g.x))
    sys = System(g, [ConsSpecies(7, 128; V=s, vt=0.4) for s in (1.0, -1.0)],
                 [maxwellian_raw(7, rho, fill(s, 128), 0.16 .* rho, s) for s in (1.0, -1.0)])
    P0, H0 = invariants(sys)
    for _ in 1:3000
        step_rk4!(sys, compute_dt(sys))
    end
    P, H = invariants(sys)
    @test abs(P - P0) < 1e-13
    @test abs(H - H0) / H0 < 1e-8
end

# ---------------------------------------------------------------- WENO5-Z, SSPRK(10,4), MOOD

@testset "local speeds = legacy Maxwellian bound" begin
    for (N, c) in ((3, 1.732), (4, 2.812), (5, 4.918), (6, 6.548), (7, 8.334))
        sp = WenoSpecies(N, 8; V=0.0, vt=1.0)
        v, ok = local_speed(sp, SVector{N}(maxwellian_raw(N, [1.0], [0.0], [1.0], 0.0)[1, :]), 1.0)
        @test ok
        @test isapprox(v, hi_speed_coef(N); rtol=1e-8)
        @test isapprox(v, c; atol=1e-3)
    end
end

@testset "realizability and Maxwellian shrink" begin
    A = maxwellian_raw(7, fill(1.0, 4), fill(0.3, 4), fill(1.0, 4), 0.0)
    @test realizable(row(Val(7), A, 1))
    A[2, 5] = 0.5 * A[2, 3]^2 / A[2, 1]            # r < p²/ρ: not realizable
    @test !realizable(row(Val(7), A, 2))
    a_before = A[2, 1:3]
    @test shrink_row!(A, 2, Val(7))
    @test realizable(row(Val(7), A, 2))
    @test isapprox(A[2, 1:3], a_before; rtol=1e-14)     # ρ, ρu, energy unchanged
    B = maxwellian_raw(4, [1.0, 1.0], [0.3, 0.3], [1.0, -0.1], 0.0)
    @test realizable(row(Val(4), B, 1))
    @test !realizable(row(Val(4), B, 2))
end

@testset "WENO eigenmode, 5th order ($name)" for (name, lin, target) in (
        ("Langmuir 7M", [LinSpecies(7, 1.0, 1.0, 0.0, 1.0, -1.0)], 1.416 - 0.152im),
        ("two-stream 7M", [LinSpecies(7, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.2385im),
        ("two-stream 4M", [LinSpecies(4, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.244im),
        ("two-stream 3M", [LinSpecies(3, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.2606im))
    errs = map((32, 64)) do nx
        ωe, ωn = eigenmode_frequency(:weno, lin, 0.5, nx, 10.0; target=target)
        abs(ωn - ωe) / abs(ωe)
    end
    @test errs[2] < 2e-6
    @test log2(errs[1] / errs[2]) > 4.8
end

@testset "WENO two-stream: no limiter before saturation, survives saturation" begin
    g = Grid(128, 4pi)
    rho = @. 0.5 * (1 + 1e-3 * cos(0.5 * g.x))
    sys = System(g, [WenoSpecies(7, 128; V=s, vt=0.4) for s in (1.0, -1.0)],
                 [maxwellian_raw(7, rho, fill(s, 128), 0.16 .* rho, s) for s in (1.0, -1.0)])
    P0, H0 = invariants(sys)
    t = 0.0
    while t < 28.0
        dt = min(compute_dt(sys), 28.0 - t)
        step_ssprk104!(sys, dt)
        t += dt
    end
    @test sum(sum(sp.stats) for sp in sys.species) == 0
    P, H = invariants(sys)
    @test abs(P - P0) < 1e-13
    @test abs(H - H0) / H0 < 1e-7
    _, _, _, nan_t = run!(sys; t_end=12.0, stepper=step_ssprk104!)
    @test isnan(nan_t)
    @test sum(sp.stats[4] for sp in sys.species) == 0
    @test abs(invariants(sys)[1] - P0) < 1e-12
end

@testset "two-stream $(N)M, $scheme: survives to t = 40" for N in (3, 4), scheme in (:weno, :conservative, :legacy)
    sys = case_system(:twostream; N, scheme)
    _, _, _, nan_t = run!(sys; t_end=40.0, stepper=scheme === :weno ? step_ssprk104! : step_rk4!)
    @test isnan(nan_t)
    scheme === :weno && @test sum(sp.stats[4] for sp in sys.species) == 0
end

@testset "run_case writes a run folder" begin
    out = mktempdir()
    r = redirect_stdout(devnull) do
        run_case(:electron; N=3, scheme=:legacy, t_end=0.5, out=out)
    end
    @test r.t[end] == 0.5 && isnan(r.nan_time)
    @test all(isfile(joinpath(out, f * ".npy")) for f in ("t", "amp", "snap_prim", "x"))
    @test occursin("N = 3", read(joinpath(out, "info.txt"), String))
end

# ---------------------------------------------------------------- one sweep point per case vs the exact kinetic root
@testset "damping vs exact kinetic ($name)" for (name, nx, L, field, T, q, t_end, exact) in (
        ("electron k = 0.5", 128, 4pi, :electron, 1.0, -1.0, 40.0, -0.153359),
        ("ion τ = 0.56", 256, 100.0, :boltzmann, 0.56, 1.0, 300.0, -0.028869))
    g = Grid(nx, L)
    rho = @. 1 + 0.01 * cos(2pi / L * g.x)
    sys = System(g, [WenoSpecies(7, nx; V=0.0, vt=sqrt(T), charge=q)], [maxwellian_raw(7, rho, zeros(nx), T .* rho, 0.0)];
                 field=field)
    t, amp, _, nan_t = run!(sys; t_end=t_end, stepper=step_ssprk104!)
    @test isnan(nan_t)
    i = findall(j -> 1 < j < length(amp) && amp[j] > amp[j-1] && amp[j] >= amp[j+1] && t[j] > 0.1 * t_end, eachindex(amp))
    γ = (log(amp[i[end]]) - log(amp[i[1]])) / (t[i[end]] - t[i[1]])
    @test abs(γ / exact - 1) < 0.02
    @test sys.species[1].stats == [0, 0, 0, 0]
end
