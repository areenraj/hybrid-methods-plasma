"""Regenerates ref/ (regression data for LegacySpecies) from the original Python solver fv_core.py.

    PYTHONDONTWRITEBYTECODE=1 python3 scripts/make_reference.py <path to hybrid-methods-plasma> [out]

fv_core.py lives on the main/testing branches of github.com/areenraj/hybrid-methods-plasma; it is imported read-only.
Each case folder holds .npy arrays; matrices are stored with shape (N, nx).
"""
import os
import sys
import numpy as np

sys.dont_write_bytecode = True
if len(sys.argv) < 2:
    sys.exit(__doc__)
REPO = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref")
sys.path.insert(0, REPO)
import fv_core as F  # noqa: E402

N_STEPS = 300
MODELS = {3: "hammett_perkins", 4: "4moment_hammett_perkins"}


def maxwellian(rho, m, p, N):
    return np.stack([rho, m, p, 0 * rho, 3 * p**2 / rho, 0 * rho, 15 * p**3 / rho**2][:N])


def perturb(U, x, L, rng, rel=1e-2):
    V = U.copy()
    for l in range(U.shape[0]):
        scale = max(np.max(np.abs(U[l])), np.max(np.abs(U[2])) ** (l / 2) if l >= 3 else 0.0, 1e-3)
        for m in range(1, 9):
            V[l] += rel * scale * rng.standard_normal() / m * np.cos(2 * np.pi * m * x / L + rng.uniform(0, 2 * np.pi))
    return V


def save(case, **arrs):
    d = os.path.join(OUT, case)
    os.makedirs(d, exist_ok=True)
    for name, a in arrs.items():
        np.save(os.path.join(d, name + ".npy"), np.asarray(a, dtype=np.float64))


def run(grid, solvers, Us, field, n_steps):
    def efield(Vs):
        rho = sum(V[0] for V in Vs)
        return grid.poisson_e(rho) if field == "electron" else grid.poisson_ion(rho, 1.0)

    def rhs(Vs):
        E = efield(Vs)
        return [s.rhs(V, E) for s, V in zip(solvers, Vs)]

    t, ts, amp = 0.0, [0.0], [np.abs(np.fft.fft(efield(Us))[1]) * 2 / grid.nx]
    for _ in range(n_steps):
        dt = min(s.compute_dt(V) for s, V in zip(solvers, Us))
        k1 = rhs(Us)
        k2 = rhs([V + 0.5 * dt * a for V, a in zip(Us, k1)])
        k3 = rhs([V + 0.5 * dt * a for V, a in zip(Us, k2)])
        k4 = rhs([V + dt * a for V, a in zip(Us, k3)])
        Us = [V + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d) for V, a, b, c, d in zip(Us, k1, k2, k3, k4)]
        t += dt
        ts.append(t)
        amp.append(np.abs(np.fft.fft(efield(Us))[1]) * 2 / grid.nx)
    return Us, np.array(ts), np.array(amp)


def case_twostream(N):
    model = MODELS.get(N, f"{N}moment_hammett_perkins")
    nx, k, alpha, T0 = 128, 0.5, 1e-3, 0.16
    L = 2 * np.pi / k
    g = F.Grid(nx, L)
    kw = dict(charge_sign=-1, gamma=3.0, cs2=1.0, vt=0.4, CFL=0.1, rho_floor=1e-10, p_floor=1e-10)
    s = [F.FluidSolver(g, model, **kw) for _ in range(2)]
    rho = 0.5 * (1 + alpha * np.cos(k * g.x))
    Us = [maxwellian(rho, sg * rho, T0 * rho, N) for sg in (1.0, -1.0)]
    E0 = g.poisson_e(Us[0][0] + Us[1][0])
    rng = np.random.default_rng(N)
    Up = [perturb(U, g.x, L, rng) for U in Us]
    Ep = g.poisson_e(Up[0][0] + Up[1][0])
    coef = np.sqrt(s[0].gamma) if N == 3 else s[0]._4m_lam0_coef if N == 4 else s[0]._hi_coef
    out = dict(params=[nx, L, 0.4, -1.0, 0.1, N],
               U1_0=Us[0], U2_0=Us[1], E_0=E0, rhs1_0=s[0].rhs(Us[0], E0), rhs2_0=s[1].rhs(Us[1], E0),
               dt_0=[min(s[0].compute_dt(Us[0]), s[1].compute_dt(Us[1]))],
               U1_p=Up[0], U2_p=Up[1], E_p=Ep, rhs1_p=s[0].rhs(Up[0], Ep), rhs2_p=s[1].rhs(Up[1], Ep),
               dt_p=[min(s[0].compute_dt(Up[0]), s[1].compute_dt(Up[1]))], coef=[coef])
    if N in (3, 4, 7):
        Un, ts, amp = run(g, s, Us, "electron", N_STEPS)
        out.update(U1_n=Un[0], U2_n=Un[1], t=ts, amp=amp)
    save(f"twostream{N}", **out)


def case_landau(ion):
    N, model = 7, "7moment_hammett_perkins"
    if ion:
        tau, L, nx, vt, cs, CFL, field = 0.5, 100.0, 256, np.sqrt(0.5), +1.0, 0.2, "ion"
        k, p0 = 2 * np.pi / L, tau
    else:
        k, nx, vt, cs, CFL, field = 0.5, 128, 1.0, -1.0, 0.2, "electron"
        L, p0 = 2 * np.pi / k, 1.0
    g = F.Grid(nx, L)
    s = F.FluidSolver(g, model, charge_sign=cs, vt=vt, gamma=3.0, cs2=1.0, CFL=CFL, rho_floor=1e-10, p_floor=1e-10)
    rho = 1.0 + 0.01 * np.cos(k * g.x)
    U = maxwellian(rho, 0 * rho, p0 * np.ones_like(rho), N)
    E = g.poisson_ion(U[0], 1.0) if ion else g.poisson_e(U[0], 1.0)
    rng = np.random.default_rng(11 if ion else 10)
    Up = perturb(U, g.x, L, rng)
    Ep = g.poisson_ion(Up[0], 1.0) if ion else g.poisson_e(Up[0], 1.0)
    Un, ts, amp = run(g, [s], [U], field, N_STEPS)
    save("ion7" if ion else "landau7", params=[nx, L, vt, cs, CFL, N], U_0=U, E_0=E, rhs_0=s.rhs(U, E),
         U_p=Up, E_p=Ep, rhs_p=s.rhs(Up, Ep), dt_p=[s.compute_dt(Up)], U_n=Un[0], t=ts, amp=amp)


if __name__ == "__main__":
    for N in (3, 4, 5, 6, 7):
        case_twostream(N)
    case_landau(False)
    case_landau(True)
    print("reference written to", os.path.abspath(OUT))
