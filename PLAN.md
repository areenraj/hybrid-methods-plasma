# LandauFluid.jl — plan

A fast, robust re-implementation of the 1D electrostatic Landau-fluid moment models from `hybrid-methods-plasma` (`fv_core.py`). **Scope: the Landau closure only** (Grad local part + Hunana et al. 2019 Padé/Hilbert correction, coefficients frozen at $T_0$). The ExtGram closure, the Landau/ExtGram switch and the latch are *not* ported.

## Decisions (defaults; change any of them)

| | choice |
|---|---|
| language | Julia (FFTW.jl; no other dependencies in M1) |
| models | the 5-, 6- and 7-moment hierarchies (one code path, as in `fv_core`); 7M is the primary target |
| cases | electron Landau damping, ion-acoustic (Boltzmann electrons), N-beam two-stream / bump-on-tail |
| geometry | 1D, periodic, uniform grid (the FFT-based Hilbert closure needs it) |
| I/O | each run writes a folder of `.npy` arrays; analysis and plots stay in Python |
| hardware | CPU; threads over species and over runs, not over cells |
| repository | local git repo at `~/Documents/LandauFluid.jl`, nothing pushed |

## Model

Per species $s$ (charge $q_s = \pm 1$, $m = 1$) the moment hierarchy, closed at $W_N$:

$$
\partial_t W_l + \partial_x\big(u W_l + W_{l+1}\big) = -l\,W_l\,\partial_x u + l\,\frac{W_{l-1}}{\rho}\,\partial_x p
$$

$$
W_N = W_N^{\rm Grad}(\rho, p, \dots) + \tilde W_N[\text{Padé, Hilbert, frozen } T_0]
$$

Fields: $\partial_x E = 1 - \sum_s \rho_s$ (electrons), or the Boltzmann-electron relation for ion acoustic.

## Milestones

| | content | acceptance |
|---|---|---|
| **M1** | legacy port: the exact `fv_core` scheme (central variables, MUSCL + van Leer, Rusanov with the Maxwellian speed bound, spectral source terms, spectral closure, RK4) | RHS matches Python to ~1e-13; short runs match to ~1e-10; benchmark vs Python |
| **M2** | conservative formulation: raw moments in each species' frame, $\partial_t u_k + \partial_x(u_{k+1} + V_s u_k) = q_s k E u_{k-1}$; closure in flux form, Hilbert part at faces via an FFT half-cell shift | exact-eigenmode test converges to the analytic $\omega$; momentum conserved to round-off; energy drift measured (not exact: the continuity flux carries Rusanov dissipation, the field is spectral) |
| **M3** | robust numerics: WENO5-Z on scale-free primitives, HLL with speeds from the companion characteristic polynomial, SSPRK(10,4), positivity limiter, MOOD realizability check, Maxwellian-shrink projection as a last resort | 5th-order convergence on the eigenmode test; numerical damping < 0.1% at nx = 256; every limiter activation counted |
| **M4** | cases and validation: electron k sweep, ion τ sweep, two-stream and multi-beam vs the cached NuFI runs and linear theory; threaded sweeps | NuFI comparison tables reproduced |

## Numerics (M2–M3), why

- **Conservative raw moments in the species frame** remove the non-conservative products and their spectral derivatives, and keep the dynamic range small for fast beams. Total momentum becomes an exact discrete invariant. Energy is exact only in the continuum: the closure enters only equation $N-1 \ge 3$, but discretely the field is spectral while the continuity flux is upwinded.
- **Closure in flux form**: the Hilbert correction is evaluated directly at faces ($\hat g\, e^{ik\Delta x/2}$), so no derivative of a discontinuous field and no Gibbs ringing.
- **WENO5-Z** in $(\rho, u, T, q/\rho T^{3/2}, \dots)$: higher order and sharper saturation fronts. *Correction (M2 finding):* on an exact eigenmode, the MUSCL scheme's damping error at nx = 128 is only 0.1–0.2% (see Status), not the 2–4% in `docs/moment_closures.md` §8.2. That figure was most likely produced by the measurement: a non-eigenmode initial condition and an envelope fit over several damped modes. The main M3 gains are therefore robustness and a larger time step, not accuracy at nx = 128.
- **HLL** with the extreme real roots of the characteristic polynomial (the local flux Jacobian is a companion matrix); Newton from an upper bound, complex roots reported as loss of hyperbolicity.
- **SSPRK(10,4)**: about 5× fewer steps than RK4 at CFL 0.1.
- **Realizability**: $\rho, T > 0$ at faces; after each stage, cells whose Hankel matrix is not positive definite are recomputed at first order (MOOD); last resort shrinks $W_{l\ge3}$ toward the local Maxwellian (keeps $\rho$, $\rho u$, energy).

## Performance

No allocations in the RHS, preallocated real FFTs, one flux evaluation per face (the Python code evaluates every face flux twice), columns = moments (contiguous in $x$).

Measured (M1, 7M two-stream, nx = 128, 2 species, laptop, nothing else running):

| | per RK4 step | run to breakdown at $t = 33.5$ |
|---|---|---|
| Python `fv_core` | 1185 µs | about 35 s |
| LandauFluid, legacy scheme | 31.5 µs (38× faster), 0 bytes allocated | 0.94 s |

The 273 s quoted earlier for Python came from 6 runs sharing the CPU. M3 adds a larger stable time step (SSPRK at CFL about 0.6, against RK4 at 0.1).

## Validation

1. Regression against Python `fv_core` (reference arrays generated by `scripts/make_reference.py`, which imports `fv_core` read-only).
2. Exact linear eigenmodes (dispersion relation of the fluid model) and convergence order.
3. Cached NuFI runs: electron damping, ion-acoustic damping, two-stream.
4. Invariants and limiter statistics.

## Known limit

Better numerics remove NaNs and numerical damping. They do not make the frozen-$T_0$ closure valid in saturation, where it loses hyperbolicity as the distribution distorts. The code reports where and when that happens instead of hiding it.

## Status

- [x] M1 legacy port. `test/runtests.jl`, 47 tests, all pass:
  - the RHS equals Python's to round-off (error < 1e-13 of the differenced flux terms) for N = 5, 6, 7, on Maxwellian and perturbed states;
  - 300-step RK4 runs (two-stream 7M, electron Landau 7M, ion-acoustic 7M) agree to < 1e-9;
  - the full two-stream run breaks down at t = 33.5197364113 (Python: 33.5197364115), and its |E_k| trace agrees with the cached Python run to about 1e-13.
- [x] M2 conservative formulation (`src/closure.jl`, `src/conservative.jl`, `src/linear.jl`, `src/eigenmode.jl`). 61 tests pass:
  - **Linear theory:** the exact linear theory of the continuum model (`dispersion`) reproduces the Python values. 7M two-stream γ = 0.2384795328; 7M Langmuir ω = 1.4161203631 − 0.1522195890i; 5M and 6M damping rates match docs §8.2.
  - **Closure:** the Padé correction equals the legacy one to 1e-14; raw ↔ central round-trips to 2e-16.
  - **Eigenmode convergence** (`examples/eigenmode.jl`), relative error in ω:

    | | nx = 64 | nx = 128 | nx = 256 |
    |---|---|---|---|
    | Langmuir 7M, legacy | 1.6e-3 | 2.5e-4 | 5.2e-5 |
    | Langmuir 7M, conservative | 1.6e-3 | 2.3e-4 | 4.8e-5 |
    | two-stream 7M, legacy | 1.9e-3 | 1.5e-4 | 1.3e-5 |
    | two-stream 7M, conservative | 2.3e-3 | 2.4e-4 | 1.1e-5 |

    The order is between 2.3 and 4.4.
  - **Nonlinear two-stream** (`examples/twostream.jl`): γ = 0.2306 (legacy 0.2307); |E_k| matches legacy to < 5e-4 in t ∈ [12, 30]. It breaks down at t = 33.65 (legacy 33.52), the same failure.
  - **Invariants:** momentum is conserved to 7e-15 up to the breakdown. Energy drifts 1e-7 by t = 20 and 3e-3 near saturation.
  - **Cost:** 77 µs/step (legacy 29 µs/step). The per-face raw ↔ central conversion dominates; M3 reconstructs primitives directly.
- [x] M3 robust numerics (`src/weno.jl`). 85 tests pass. Two design changes from the plan:
  - **Finite-difference WENO5-Z** (Shu–Osher, point values) with local Lax–Friedrichs flux splitting, instead of finite-volume WENO on primitives plus HLL. The nonlocal closure and the field source are pointwise products, and only the point-value form reaches genuine 5th order without deconvolution. The face positivity limiter is replaced by MOOD.
  - **Speeds:** the extreme roots of the companion characteristic polynomial (Grad + non-Hilbert Padé terms, closure gradient by complex step), found by Newton from the Cauchy bound, with a Fujiwara fallback (counted). They are computed once per step. At a Maxwellian they equal the legacy bounds 4.918 / 6.548 / 8.334.
  - **Time stepping:** Ketcheson SSPRK(10,4), default CFL 3 (eigenmode tests are stable up to at least CFL 5).
  - **Realizability:** MOOD after every forward-Euler stage (first-order Rusanov fluxes on the faces of failed cells, up to 3 passes), then a Maxwellian shrink of W_{l≥3} that keeps ρ, ρu and p. Counters are kept per species.
  - **Eigenmode convergence**, relative error in ω (Langmuir and two-stream 7M):

    | nx | 16 | 32 | 64 | 128 |
    |---|---|---|---|---|
    | Langmuir | 4.4e-4 | 1.4e-5 | 4.4e-7 | 1.4e-8 |
    | two-stream | 1.4e-3 | 4.4e-5 | 1.4e-6 | 4.3e-8 |

    The order is 5.00. At nx = 128 the error is 1e-8, against 2e-4 for MUSCL.
  - **Nonlinear 7M two-stream** (matched IC, nx = 128): γ = 0.2316 (NuFI 0.2310). The limiters stay inactive until t = 30.07; momentum is conserved to 1e-14 and energy drifts 2e-10 by t = 25. **The run reaches t = 40 with no NaN**, the first 7M run to do so (legacy breaks down at 33.5). After t = 30, MOOD and the shrink limiter act on many cells, the post-saturation level is not grid converged (⟨|E_k|⟩ for t = 35–40 is 0.09 / 0.13 / 0.08 at nx = 64 / 128 / 256, against NuFI 0.27), and energy drifts 6% by t = 40. That's the closure's known limit, now contained instead of fatal.
  - **Cost** (2 species, nx = 128, 0 bytes allocated per step): 480 µs per SSPRK(10,4) step. A step is CFL 3 instead of RK4 at CFL 0.1, so t = 40 takes 684 steps and **0.43 s** (legacy: 29,681 steps to t = 33.5 in 0.94 s; Python about 35 s).
- [x] M4 cases and validation (`examples/m4_sweeps.jl`, `scripts/m4_analysis.py`; output in `runs/m4/summary.md` and `damping_sweeps.png`). The test suite passes, including one sweep point per case against the exact kinetic root.
  - **Runs:** 113, all with the M3 scheme, on 4 threads, in 40 s wall time (77 s of run time). The sweeps cover electron k = 0.23–0.65 (20 points) and ion τ = 0.1–1.25 (16 points) for 5M/6M/7M, plus two-stream, bump-on-tail and the 8-beam fit.
  - **Damping sweeps:** the limiter never activated.

    | mean \|γ − γ_NuFI\|/\|γ_NuFI\| | 5M | 6M | 7M |
    |---|---|---|---|
    | electron k ≥ 0.3, Python | 10.3% | 4.0% | 2.0% |
    | electron k ≥ 0.3, LandauFluid | 10.4% | 4.1% | 2.1% |
    | ion, Python | 8.5% | 2.4% | 1.9% |
    | ion, LandauFluid | 8.8% | 2.7% | 1.9% |

    The NuFI tables are reproduced.
  - **7M against the exact kinetic root:** 0.6% (electron) and 0.6% (ion), smaller than NuFI's own 2.0–2.3% error. Comparisons against NuFI at this level are now limited by NuFI's accuracy.
  - **Two-stream:** γ = 0.2318 / 0.2310 / 0.2316 for 5M / 6M / 7M (NuFI 0.2310). All three reach t = 40; Python 6M/7M NaN at 31.7 / 33.5. The post-saturation level is still below NuFI (0.06–0.13 against 0.27), which is the closure limit.
  - **Multi-beam:**

    | case | fitted γ | linear theory | note |
    |---|---|---|---|
    | bump-on-tail, k = 0.3 | 0.1942 | 0.1981 | |
    | 8-beam fit of c² e^{−c²/2} | 0.2537 | 0.2556 | reaches t = 50; the Python version NaN'd at t = 20.7 |

    The limiters are heavily active after saturation in both.

## Code review (2026-12-05)

- Removed duplication: the closure fields, van Leer slopes, Padé spectrum assembly and raw → central conversion now each exist once (`src/closure.jl`). `accumulate!` moved to `grid.jl`, `grad_part` to `closure.jl`.
- Removed dead code: `closure_field`, the WENO face-speed buffer `ah`, an unused argument in `make_reference.py`.
- WENO speeds are no longer a hidden dependency of `rhs!`: `update_speeds!` marks them valid, `step_ssprk104!` refreshes them if stale and invalidates them after the step. Limiter counters are named (`STAT_*`). `realizable` / `shrink_row!` no longer take an unused species argument.
- **FFTW plans: `MEASURE` → `ESTIMATE`.** `MEASURE` chose FFT algorithms by timing, so the rounding, and with it chaotic runs such as the legacy two-stream breakdown (29,681 / 30,099 / 30,387 steps in three runs), changed from run to run. With `ESTIMATE`, repeated runs are bit-identical; speed is unchanged.
- **Verification:**
  - the WENO and conservative two-stream outputs are bit-identical to before the review;
  - all 91 tests pass;
  - the M4 damping tables are unchanged. Only the post-saturation entries moved at the last digit, from the FFT rounding change.

## Standalone code base (2026-12-05)

`landaufluid-julia` is an orphan branch that holds only this project at its root. To be self-contained:
- the fitters were copied into `scripts/fitting.py`;
- the NuFI reference runs were copied into `data/nufi/` (9.4 MB);
- the sweep and analysis scripts were renamed `examples/validation_sweeps.jl` and `scripts/validation_analysis.py`.

The analysis reproduces the earlier tables from these files alone. Milestone names (M1–M4) in this document refer to the history above.
