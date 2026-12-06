# Padé closure constants, Hunana et al. 2019 eqs. 276 (R32), 292 and 324 (R43), 464 (R53), 475 (R64), 478 (R75)

const R32_T = 2.0 / sqrt(pi)

const R43_D1 = 2.0 * sqrt(pi) / (3.0 * pi - 8.0)
const R43_beta1 = (32.0 - 9.0 * pi) / (6.0 * pi - 16.0)

const R53_den = 9.0 * pi^2 - 69.0 * pi + 128.0
const R53_Ar = (104.0 - 33.0 * pi) * sqrt(pi) / (2.0 * R53_den)
const R53_Aq = (81.0 * pi - 256.0) / (2.0 * R53_den)
const R53_AT = 3.0 * (160.0 - 51.0 * pi) * sqrt(pi) / (4.0 * R53_den)
const R53_Au = (135.0 * pi^2 - 750.0 * pi + 1024.0) / (2.0 * R53_den)

const R64_den = 801.0 * pi^2 - 5124.0 * pi + 8192.0
const R64_e5 = 3.0 * (180.0 * pi^2 - 1197.0 * pi + 1984.0) * sqrt(pi) / R64_den
const R64_er = 3.0 * (675.0 * pi^2 - 4728.0 * pi + 8192.0) / (2.0 * R64_den)
const R64_eq = 3.0 * (285.0 * pi - 896.0) * sqrt(pi) / (2.0 * R64_den)
const R64_eT = 3.0 * (7065.0 * pi^2 - 43056.0 * pi + 65536.0) / (4.0 * R64_den)
const R64_eu = 9.0 * (450.0 * pi^2 - 2799.0 * pi + 4352.0) * sqrt(pi) / R64_den

const R75_den = 10800.0 * pi^3 - 120915.0 * pi^2 + 440160.0 * pi - 524288.0
const R75_a6 = 18.0 * (1545.0 * pi^2 - 9743.0 * pi + 15360.0) * sqrt(pi) / R75_den
const R75_b5 = 3.0 * (52425.0 * pi^2 - 331584.0 * pi + 524288.0) / (2.0 * R75_den)
const R75_br = 3.0 * (7875.0 * pi^2 - 50490.0 * pi + 80896.0) * sqrt(pi) / R75_den
const R75_bq = 3.0 * (162000.0 * pi^3 - 1758825.0 * pi^2 + 6263040.0 * pi - 7340032.0) / (4.0 * R75_den)
const R75_bT = 27.0 * (15825.0 * pi^2 - 99260.0 * pi + 155648.0) * sqrt(pi) / (2.0 * R75_den)
const R75_bu = 3.0 * (189000.0 * pi^3 - 1612215.0 * pi^2 + 4534656.0 * pi - 4194304.0) / (2.0 * R75_den)

"""Max |eigenvalue| / sqrt(T) of the local (non-Hilbert) linearised N-moment system about a Maxwellian."""
function hi_speed_coef(N::Int)
    W0 = (1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 15.0, 0.0)
    M = zeros(N, N)
    M[1, 2] = 1.0
    M[2, 3] = 1.0
    for l in 2:N-1
        M[l+1, 2] = (l + 1) * W0[l+1]
        M[l+1, 3] = -l * W0[l]
        l + 1 < N && (M[l+1, l+2] = 1.0)
    end
    c = zeros(N)
    vth2 = 2.0
    if N == 4
        c[1] = -3.0 - R43_beta1 * vth2
        c[3] = 6.0 + R43_beta1 * vth2
    elseif N == 5
        c[4] = -R53_Aq * vth2
        c[2] = -R53_Au * vth2
    elseif N == 6
        c[1] = -30.0 + 3.0 * R64_er * vth2 + R64_eT * vth2^2
        c[3] = 45.0 - 6.0 * R64_er * vth2 - R64_eT * vth2^2
        c[5] = R64_er * vth2
    elseif N == 7
        c[6] = -R75_b5 * vth2
        c[4] = -(R75_bq * vth2^2 - 45.0)
        c[2] = -R75_bu * vth2^2
    end
    M[N, :] .+= c
    return maximum(abs, eigvals(M))
end
