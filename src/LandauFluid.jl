module LandauFluid

using FFTW, LinearAlgebra, Printf, StaticArrays

include("constants.jl")
include("grid.jl")
include("closure.jl")
include("legacy.jl")
include("system.jl")
include("conservative.jl")
include("weno.jl")
include("linear.jl")
include("eigenmode.jl")
include("npy.jl")
include("run.jl")

export Grid, LegacySpecies, ConsSpecies, WenoSpecies, System, LinSpecies
export maxwellian_state, maxwellian_raw, step_rk4!, step_ssprk104!, run!, invariants, dispersion, eigenmode_frequency
export write_npy, read_npy, simulate, case_system, run_case

end
