# LandauFluid.jl

*This is the Julia port - ported by Claude - of my original code that I wrote in python for a class project in a plasma course during my masters. Some bells and whistles like higher order schemes have been added - along with making the code order of magnitudes faster.*

A fast, robust solver for 1D electrostatic Landau-fluid models: the 3- to 7-moment fluid hierarchies closed with Padé approximants of the kinetic response (Hammett & Perkins 1990, Hunana et al. 2019). Kinetic Landau damping is included through a Hilbert-transform closure. Any number of species or beams interact through one self-consistent electric field.

**Features**

- 3-, 4-, 5-, 6- and 7-moment models (closures R32, R43, R53, R64, R75), one code path; any number of species (electron beams, bump-on-tail, ions with Boltzmann electrons).
- Fifth-order conservative FD-WENO5-Z in space with exact local wave speeds; SSPRK(10,4) in time at CFL 3.
- Realizability limiting (MOOD + Maxwellian projection): runs survive nonlinear saturation, and every intervention is counted.
- Exact linear theory of the fluid model (`dispersion`) and eigenmode-based verification.
- No allocation per time step, bit-reproducible runs. A 7-moment two-stream run to t = 40 takes under half a second.

## Installation

Requires Julia ≥ 1.10. Python with numpy, scipy and matplotlib is only needed for the analysis scripts.

```bash
git clone -b landaufluid-julia --single-branch https://github.com/areenraj/hybrid-methods-plasma.git LandauFluid.jl
cd LandauFluid.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl          # 148 tests, ~15 s
```

## Quick start

From the Julia REPL (`julia --project=.` in this folder):

```julia
using LandauFluid
run_case(:twostream)                                  # 7 moments, WENO, nx = 128, t = 40 → runs/twostream7_weno_128
run_case(:twostream; N=4)                             # 4 moments → runs/twostream4_weno_128
run_case(:twostream; N=3, scheme=:legacy)             # 3 moments, original Python scheme
run_case(:electron; N=5, param=0.4)                   # electron Landau damping, k = 0.4
run_case(:ion; N=6, param=0.5)                        # ion-acoustic damping, τ = 0.5
r = run_case(:twostream; N=4, nx=256, t_end=30.0);    # r.t, r.amp, r.E_energy, r.energy, r.sys
```

`run_case(case; N, scheme, nx, param, t_end, out)`: `case` is `:twostream`, `:electron` (`param` = k) or `:ion` (`param` = τ); `scheme` is `:weno` (default), `:conservative` or `:legacy`. `case_system` returns the same setups as a `System` without running them.

From the shell:

```bash
julia --project=. examples/twostream.jl weno 128 4    # two-stream instability: scheme, nx, N
julia --project=. examples/eigenmode.jl               # accuracy and convergence order
julia -t 4 --project=. examples/validation_sweeps.jl   # full validation set (113 runs, ~40 s)
python3 scripts/validation_analysis.py                # tables and plots vs NuFI → runs/validation/
```

Results are written to `runs/<case>/` as `.npy` files: time traces `t`, `amp` (|E_k|), `E_energy`, `momentum`, `energy`, `nan_time`; snapshots `snap_t`, `snap_prim` (ρ, u, T, q per species), `snap_E`, `x`.

## Plotting

| command | output |
|---|---|
| `julia --project=. examples/landau_damping.jl electron 0.5 [N] [nx] [scheme]` | electron Landau damping run (k = 0.5); `ion 0.5` for ion-acoustic (τ = 0.5) |
| `python3 scripts/plot_trace.py runs/twostream7_weno_128 [more runs]` | `trace.png`: \|E_k\|(t) with fitted γ, NuFI and the exact kinetic rate; field energy; total-energy drift |
| `python3 scripts/plot_snapshots.py runs/twostream7_weno_128 --times 0 25 32 40` | `snapshots.png`: ρ, u, T, E(x) per species at those times (`--fields rho,u,T,q,E`) |
| `python3 scripts/plot_snapshots.py runs/twostream7_weno_128 --movie movie.mp4` | movie of the profiles with \|E_k\|(t) (`.gif` if ffmpeg is missing) |
| `python3 scripts/validation_analysis.py` | validation tables and damping-rate sweep plot |

Pass several run folders to `plot_trace.py` to overlay them, e.g. `runs/twostream7_weno_128 runs/twostream7_legacy_128`.

```python
import numpy as np
t, Ek = np.load("runs/twostream7_weno_128/t.npy"), np.load("runs/twostream7_weno_128/amp.npy")
```

## Usage

For your own set-ups, build a `System` and run it with `run!` (traces only) or `simulate` (writes a run folder for the plot scripts):

```julia
using LandauFluid

N, nx, k = 7, 128, 0.5
g = Grid(nx, 2pi / k)
rho = @. 0.5 * (1 + 1e-3 * cos(k * g.x))
U = [maxwellian_raw(N, rho, fill(V, nx), 0.16 .* rho, V) for V in (1.0, -1.0)]
sys = System(g, [WenoSpecies(N, nx; V=V, vt=0.4) for V in (1.0, -1.0)], U)
t, Ek, field_energy, nan_time = run!(sys; t_end=40.0, stepper=step_ssprk104!)
# or: simulate(sys, 40.0, "runs/mycase"; info=["case" => "twostream", "param" => 0.0, "N" => N, "scheme" => "weno"])
```

| parameter | meaning |
|---|---|
| `N` | number of moments: 3, 4, 5, 6 or 7 |
| `V` | drift velocity of the species (also its reference frame) |
| `vt` | $\sqrt{T}$ of the species; the closure is linearised about this temperature |
| `charge` | −1 for electrons (default), +1 for ions |
| `System(...; field=:boltzmann)` | ion-acoustic problems with Boltzmann electrons; default `:electron` |

Units: $m = |q| = \omega_p = 1$. Write one script per case and run it with `julia --project=. myrun.jl`.

## Schemes

| species type | scheme | use |
|---|---|---|
| `WenoSpecies` | conservative FD-WENO5-Z, local Lax–Friedrichs splitting, SSPRK(10,4), MOOD | default |
| `ConsSpecies` | conservative MUSCL + Rusanov, RK4 | second-order reference |
| `LegacySpecies` | the original Python scheme (central moments, MUSCL, spectral source terms, RK4; N = 4 keeps its 4HP speed bound) | regression |

## Validation

| | result |
|---|---|
| accuracy on exact eigenmodes, nx = 128 | relative error 1.4e-8, order 5.00 |
| electron and ion Landau damping, 7M | within 0.6% of the exact kinetic roots (NuFI itself: 2%) |
| two-stream instability, 7M | growth rate 0.2316 vs NuFI 0.2310; stable to t = 40 |
| 3M / 4M | Langmuir damping (k = 0.5) 39% / 27% off the exact root, as the R32 / R43 closures themselves; two-stream growth 0.2568 / 0.2382 (exact 0.2385), stable to t = 40 in all schemes |
| conservation | momentum to 1e-14; energy drift < 1e-9 before saturation |
| speed | two-stream to t = 40 in 0.43 s; full validation set in 77 CPU-seconds |

## Limitations

- The closure is linearised about a fixed temperature. After nonlinear saturation the run stays stable (the limiters engage), but the field level is not physical.
- Total energy is conserved only up to the spatial discretisation.
- 1D periodic grids. A single run uses one core; parallelism is over runs.

## Layout

```
src/        solver (closure.jl, weno.jl, conservative.jl, legacy.jl, system.jl, linear.jl, run.jl, …)
examples/   runnable cases
scripts/    plotting, validation analysis and fitters (Python)
test/       regression and verification tests
ref/        regression data from the original Python solver
data/nufi/  NuFI (kinetic Vlasov) reference runs used for validation
```

## Background

LandauFluid.jl started as a port of the Python moment solver `fv_core.py` (branches `main`/`testing` of this repository). The legacy scheme reproduces that code to round-off; `scripts/make_reference.py` regenerates the regression data from it. The NuFI reference runs in `data/nufi/` were computed with the GPU Vlasov solver NuFI.

Closures: Hammett & Perkins, PRL 64 (1990); Hammett, Dorland & Perkins, Phys. Fluids B 4 (1992); Hunana et al., arXiv:1901.09360 (2019).
