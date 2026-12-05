"""Growth/damping-rate fitters, exact kinetic roots and the NuFI loader used by the validation analysis."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import newton
from scipy.signal import find_peaks
from scipy.special import wofz

FIT_TMIN_ELECTRON = 5.0
FIT_TMIN_ION = 40.0
ION_K = 0.0628318530


def _R(z):
    return 1.0 + z * (1j * np.sqrt(np.pi) * wofz(z))


def exact_electron(k):
    """Langmuir root of k² + R(ω/(√2 k)) = 0 (Maxwellian electrons, T = 1, fixed ions)."""
    w0 = np.sqrt(1.0 + 3.0 * k * k) - 0.05j
    return complex(newton(lambda w: k * k + _R(w / (np.sqrt(2.0) * k)), w0, tol=1e-13, maxiter=200))


def exact_ion(tau, k=ION_K):
    """Ion-acoustic root with Boltzmann electrons (T_e = 1): τ + R(ζ_i) = 0."""
    w0 = k * np.sqrt(1.0 + 3.0 * tau) - 0.3j * k * np.sqrt(tau)
    return complex(newton(lambda w: tau + _R(w / (k * np.sqrt(2.0 * tau))), w0, tol=1e-14, maxiter=200))


def exact_twostream(k=0.5, v0=1.0, T=0.16, n=0.5):
    """Most unstable root of 1 + Σ_b n_b/(k² T_b) R(ζ_b) = 0 for two drifting Maxwellians at ±v0."""
    vth = np.sqrt(2.0 * T)
    return complex(newton(lambda w: 1.0 + sum(n / (k * k * T) * _R((w - k * u) / (k * vth)) for u in (v0, -v0)),
                          0.3j, tol=1e-13, maxiter=200))


def load_nufi(path):
    """NuFI statistics.csv; column 7 (0-based) is the physical |E_k|."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('"'):
                continue
            try:
                rows.append([float(p) for p in line.split(";")])
            except ValueError:
                continue
    return np.array(rows)


def refined_peaks(t, a):
    """Local maxima of a(t), refined by a parabola through ln a at the three nearest samples."""
    t = np.asarray(t, float)
    a = np.asarray(a, float)
    idx, _ = find_peaks(a)
    tp, lp = [], []
    for i in idx:
        if i == 0 or i == len(a) - 1 or np.any(a[i - 1:i + 2] <= 0):
            continue
        y0, y1, y2 = np.log(a[i - 1:i + 2])
        h0, h1 = t[i] - t[i - 1], t[i + 1] - t[i]
        A = ((y2 - y1) / h1 + (y1 - y0) / h0) / (h0 + h1)
        B = (y2 - y1) / h1 - A * h1
        if A < 0:
            s = -B / (2 * A)
            if -h0 <= s <= h1:
                tp.append(t[i] + s)
                lp.append(y1 + B * s + A * s * s)
                continue
        tp.append(t[i])
        lp.append(y1)
    return np.array(tp), np.array(lp)


def envelope_gamma(t, a, t_min, t_max=np.inf, floor_rel=1e-8, rise_tol=0.05):
    """Damping rate from a linear fit of ln(peak |E_k|) vs t, from t_min until the noise floor
    (floor_rel · max a), t_max, or the first peak rising by more than rise_tol. Returns (γ, t_peaks, ln_peaks)."""
    a = np.asarray(a, float)
    good = np.isfinite(a)
    t, a = np.asarray(t, float)[good], a[good]
    tp, lp = refined_peaks(t, a)
    floor = np.log(floor_rel * np.max(a))
    keep = []
    for j in range(len(tp)):
        if tp[j] < t_min:
            continue
        if tp[j] > t_max or lp[j] < floor:
            break
        if keep and lp[j] > lp[keep[-1]] + np.log1p(rise_tol):
            break
        keep.append(j)
    if len(keep) < 3:
        return np.nan, tp[keep], lp[keep]
    return float(np.polyfit(tp[keep], lp[keep], 1)[0]), tp[keep], lp[keep]


def growth_fit(t, a, band=(0.35, 0.85)):
    """Linear growth rate from |E_k(t)|: fit between the pre-growth minimum and the first saturation peak,
    over the part of the upper envelope inside `band` of [ln a_min, ln a_sat].
    Returns dict(gamma, t0, t1, a_sat, t_sat, t_min)."""
    t = np.asarray(t, float)
    a = np.asarray(a, float)
    fin = np.isfinite(a) & np.isfinite(t) & (a > 0)
    t, a = t[fin], a[fin]
    # the running max over ~2 time units removes the |E_k| dips from the seed's stable modes
    tu = np.arange(t[0], t[-1], 0.02)
    lu = np.interp(tu, t, np.log(a))
    env = maximum_filter1d(lu, size=int(2.0 / 0.02) | 1, mode="nearest")
    big = np.where(lu >= lu.max() - np.log(3.0))[0]
    i = big[0]
    while i + 1 < len(lu) and lu[i + 1] >= lu[i]:
        i += 1
    i_sat = i
    i_min = int(np.argmin(env[:i_sat + 1]))
    lo = env[i_min] + band[0] * (lu[i_sat] - env[i_min])
    hi = env[i_min] + band[1] * (lu[i_sat] - env[i_min])
    sel = np.arange(i_min, i_sat + 1)
    sel = sel[(env[sel] >= lo) & (env[sel] <= hi)]
    if len(sel) < 3:
        g, t0, t1 = np.nan, np.nan, np.nan
    else:
        t0, t1 = float(tu[sel[0]]), float(tu[sel[-1]])
        m = (t >= t0) & (t <= t1)
        g = float(np.polyfit(t[m], np.log(a[m]), 1)[0])
    return dict(gamma=g, t0=t0, t1=t1, a_sat=float(np.exp(lu[i_sat])), t_sat=float(tu[i_sat]),
                t_min=float(tu[i_min]))
