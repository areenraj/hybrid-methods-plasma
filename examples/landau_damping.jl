# Electron Landau damping (parameter k) or ion-acoustic damping with Boltzmann electrons (parameter τ).
#   julia --project examples/landau_damping.jl [electron|ion] [k or τ] [N] [nx] [weno|conservative|legacy]
using LandauFluid

case = Symbol(get(ARGS, 1, "electron"))
kw = Dict{Symbol,Any}(:param => parse(Float64, get(ARGS, 2, "0.5")), :N => parse(Int, get(ARGS, 3, "7")),
                      :scheme => Symbol(get(ARGS, 5, "weno")))
length(ARGS) > 3 && (kw[:nx] = parse(Int, ARGS[4]))
run_case(case; kw...)
