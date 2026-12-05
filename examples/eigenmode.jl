# Exact-eigenmode test: start from a linear eigenmode of the continuum model and measure ω under refinement.
#   julia --project examples/eigenmode.jl
using LandauFluid, Printf

cases = [
    ("Langmuir 7M, k = 0.5", [LinSpecies(7, 1.0, 1.0, 0.0, 1.0, -1.0)], 0.5, 1.416 - 0.152im, 10.0),
    ("two-stream 7M, k = 0.5", [LinSpecies(7, 0.5, 0.16, s, 0.4, -1.0) for s in (1.0, -1.0)], 0.5, 0.2385im, 10.0),
]
for (name, lin, k, target, t_end) in cases, form in (:legacy, :conservative, :weno)
    println("\n$name, $form scheme")
    prev = NaN
    for nx in (form === :weno ? (16, 32, 64, 128) : (32, 64, 128, 256))
        ωe, ωn = eigenmode_frequency(form, lin, k, nx, t_end; target=target)
        err = abs(ωn - ωe) / abs(ωe)
        order = isnan(prev) ? "" : @sprintf("order %.2f", log2(prev / err))
        @printf("  nx = %4d: ω = %.6f %+.6fi   exact %.6f %+.6fi   rel err %.2e %s\n",
                nx, real(ωn), imag(ωn), real(ωe), imag(ωe), err, order)
        prev = err
    end
end
