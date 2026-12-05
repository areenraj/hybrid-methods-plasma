# Quickstart for agents working on LandauFluid.jl

Read this first. Read `README.md` for usage and `PLAN.md` for design history and measurements.

## Scope

1D electrostatic 5/6/7-moment Landau-fluid models with the Hunana et al. 2019 Padé closures (R53, R64, R75), frozen at $T_0$. **Landau closure only**: the ExtGram closure and the Landau/ExtGram switch (experiments in the Python code base) were deliberately not ported. Don't add them unless asked.

This is a standalone code base on the orphan branch `landaufluid-julia` of `github.com/areenraj/hybrid-methods-plasma`; the Python solver it descends from lives on `main`/`testing`. Nothing here imports the Python code.

## Commands (run from this folder)

```bash
julia --project=. test/runtests.jl                    # must pass (91 tests) before any commit
julia --project=. examples/twostream.jl weno 128      # 0.4 s; WENO run to t = 40, prints limiter counters
julia --project=. examples/eigenmode.jl               # convergence orders: legacy/conservative ~2–4, weno 5.00
julia -t 4 --project=. examples/validation_sweeps.jl   # 113 runs, ~40 s; then python3 scripts/validation_analysis.py
PYTHONDONTWRITEBYTECODE=1 python3 scripts/make_reference.py <checkout of main/testing>   # regenerates ref/ from fv_core.py
```

`julia -e '...'` one-liners share global scope: wrap loops in a function, or soft-scope warnings turn into `UndefVarError`.

## Files

| file | content |
|---|---|
| `constants.jl` | Padé constants; `hi_speed_coef(N)`, the legacy speed bound (4.918 / 6.548 / 8.334) |
| `grid.jl` | `Grid` (FFTW plans, scratch spectra), `forward!`/`backward!`, `accumulate!`, Poisson solvers |
| `closure.jl` | `grad_part`, `pade_terms` (coefficient, ×n0, field column, Hilbert), field values, raw ↔ central conversions, `maxwellian_raw`, van Leer slopes |
| `legacy.jl` | `LegacySpecies`: operation-for-operation port of `fv_core.py` |
| `system.jl` | `System` (species + field), `step_rk4!`, `run!`, diagnostics |
| `conservative.jl` | `ConsSpecies`: conservative MUSCL scheme |
| `weno.jl` | `WenoSpecies`: WENO5-Z, wave speeds, MOOD/shrink, `step_ssprk104!`, `invariants` |
| `linear.jl` | exact linear theory of the continuum model: `dispersion(species, k)` |
| `eigenmode.jl` | eigenmode initial states and `eigenmode_frequency` |
| `npy.jl` | `.npy` read/write |

`scripts/fitting.py` holds the γ fitters and exact kinetic roots; `scripts/rundata.py` loads run folders and picks the NuFI and exact references for a case; `plot_trace.py` and `plot_snapshots.py` plot them. `data/nufi/` holds the NuFI reference runs (`statistics.csv`, column 7 = |E_k|).

`examples/common.jl` provides `simulate(sys, t_end, out; stepper, snap_dt, info)`, which every example uses to write traces, snapshots and `info.txt` (case, param, N, scheme). The plot scripts read `info.txt` to find their references, so new examples should go through `simulate`. Energy and momentum are recorded only for `field = :electron`: with Boltzmann electrons the conserved energy includes an electron term that isn't tracked.

## State conventions

- Units: $m = |q| = \omega_p = 1$. Each species carries `charge` = ±1, frame velocity `V`, and `vt` = $\sqrt{T_0}$; `vt` must match the species temperature.
- `U[s]` is `nx × N`.
  - **Legacy:** columns are $(\rho, \rho u, p, q, r, X_5, X_6)$, central moments in the lab frame.
  - **Conservative / WENO:** columns are raw moments in the species frame, $a_k = \int (v-V)^k f\,dv$, evolved as $\partial_t a_k + \partial_x(a_{k+1} + V a_k) = q\,k\,E\,a_{k-1}$.
- Closure: $W_N$ = Grad part (local, from the state) + $\tilde W_N$ (FFT; Hilbert = $i\,\mathrm{sgn}\,k$; $k = 0$ removed; $n_0$ = mean density of the species).
- `field = :electron` solves $\partial_x E = 1 - \sum n$. `:boltzmann` (ion acoustic) uses $E = -\partial_x \log n$.

## Invariants: don't break these

- `legacy.jl` must stay bitwise-equivalent to the Python `fv_core.py`; the tests compare to about 1e-13 against `ref/`. Its closure is written out term by term on purpose. Don't refactor its arithmetic.
- FFTW plans use `ESTIMATE`, not `MEASURE`. `MEASURE` picks algorithms by timing, so runs stopped being bitwise reproducible (legacy step counts varied between runs). `forward!` copies into `g.r` because plans need its alignment and column views may differ. `Grid.k` uses numpy's `rfftfreq` arithmetic.
- The right-hand sides, `step_rk4!`, `step_ssprk104!` and MOOD allocate 0 bytes. Check with `@allocated` after changes.
- WENO speeds: `rhs!` uses `sp.a` from `update_speeds!`. `compute_dt` refreshes them, `step_ssprk104!` refreshes stale ones and invalidates them after the step.
- Refactors must be fidelity-neutral. Snapshot `examples/twostream.jl` outputs before a change and `cmp` them after: runs are deterministic, so they must be bit-identical.

## Known results and limits

- The 7M damping sweeps are 0.6% off the exact kinetic root and about 2% off NuFI. NuFI itself is about 2% off the exact root, so it no longer resolves differences at this level.
- WENO reaches t = 40 in the 7M two-stream (Python NaN'd at 33.5). The limiters first engage at t ≈ 30, and the post-saturation field (about 0.1 against NuFI's 0.27) is a closure limit, not a numerical one.
- The "2–4% numerical damping" claimed for the Python scheme (its `docs/moment_closures.md` §8.2) is wrong: measured on exact eigenmodes it is 0.1–0.2% at nx = 128.
- No MPI. If parallelism is requested, parallelise over runs; per-run domain decomposition is a poor fit because of the global FFT closure.

## Repository conventions

- Commits and PRs carry **no AI attribution**: no `Co-Authored-By` trailers, no "Generated with" lines.
- Keep code tight: comment only what isn't obvious from the code.
- Don't commit `runs/`. Never commit NuFI source code or papers; only the NuFI output in `data/nufi/` belongs here.
- Don't merge this branch with the Python branches: the histories are deliberately unrelated.
- Ask before launching long or heavy runs on the user's laptop.
- Put equations in `.md` files (LaTeX is fine there), not in chat.
