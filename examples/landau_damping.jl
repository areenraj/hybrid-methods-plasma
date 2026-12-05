# Electron Landau damping (parameter k) or ion-acoustic damping with Boltzmann electrons (parameter τ), WENO scheme.
#   julia --project examples/landau_damping.jl [electron|ion] [k or τ] [N] [nx]
include(joinpath(@__DIR__, "common.jl"))

case = length(ARGS) > 0 ? ARGS[1] : "electron"
param = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 0.5
N = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 7
if case == "electron"
    k, T, charge, field, t_end, nx0 = param, 1.0, -1.0, :electron, 60.0, 128
else
    k, T, charge, field, t_end, nx0 = 0.0628318530, param, 1.0, :boltzmann, 450.0, 256
end
nx = length(ARGS) > 3 ? parse(Int, ARGS[4]) : nx0
out = joinpath(@__DIR__, "..", "runs", "$(case)$(N)_$(nx)_$(param)")

g = Grid(nx, 2pi / k)
rho = @. 1 + 0.01 * cos(k * g.x)
U = [maxwellian_raw(N, rho, zeros(nx), T .* rho, 0.0)]
sps = [WenoSpecies(N, nx; V=0.0, vt=sqrt(T), charge=charge)]

run!(System(g, sps, U; field=field); n_steps=2, stepper=step_ssprk104!)   # compile
simulate(System(g, sps, U; field=field), t_end, out; snap_dt=t_end / 160,
         info=["case" => case, "param" => param, "N" => N, "scheme" => "weno"])
