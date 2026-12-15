"""Wavelength model anchored on Fabry-Perot mode numbers: wavenumber is smooth in mode number."""
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from scipy.interpolate import CubicSpline

from qmost_extract import DOMAIN, nearest, rms


def mode_numbers(peaks):
    """Assign consecutive integer mode numbers, skipping spurious peaks and bridging gaps."""
    peaks = np.sort(peaks)
    sp = np.diff(peaks)
    mid = 0.5 * (peaks[1:] + peaks[:-1])
    good = np.ones(len(sp), bool)
    for _ in range(5):
        model = Chebyshev.fit(mid[good], sp[good], 3, domain=DOMAIN)
        good = abs(sp / model(mid) - 1) < 0.12
    keep = [0]
    k = [0]
    for i in range(1, len(peaks)):
        step = (peaks[i] - peaks[keep[-1]]) / model(0.5 * (peaks[i] + peaks[keep[-1]]))
        n = int(round(step))
        if n >= 1 and abs(step - n) < 0.15 * n**0.5:
            keep.append(i)
            k.append(k[-1] + n)
    return peaks[keep], np.array(k, float)


def modes_from_wavelength(peaks, wave):
    """Number comb peaks from an approximate wavelength solution: modes are even in wavenumber."""
    peaks = np.sort(peaks)
    sigma = 1e8 / wave(peaks)
    step = np.median(abs(np.diff(sigma)))
    k = np.round((sigma - sigma[0]) / step)
    good = np.ones(len(peaks), bool)
    for _ in range(5):
        fit = Polynomial.fit(k[good], sigma[good], 2)
        k = np.round(k + (sigma - fit(k)) / (fit.deriv()(k)))
        good = abs(sigma - fit(k)) < 0.25 * abs(fit.deriv()(k))
    good &= np.r_[True, np.diff(k) != 0]
    k = k[good]
    k = (k - k[0]) * np.sign(k[-1] - k[0])
    return peaks[good], k


def fit_comb_thar(comb, lines_x, reference, seed, center_half=1500, deg=3):
    """Fit 1/lambda = P(mode) using ThAr lines; mode(x) comes from interpolating the comb."""
    x, k = mode_numbers(comb)
    if np.sign(seed(x[-1]) - seed(x[0])) > 0:
        k = k[-1] - k  # wavenumber falls with increasing wavelength
    kx = CubicSpline(x, k)
    inside = (lines_x > x[0]) & (lines_x < x[-1])
    lx = lines_x[inside]
    held = np.arange(len(lx)) % 5 == 0
    km = kx(lx)
    pred = seed(lx)
    model = None
    for half, d, tol in ((center_half, 1, 0.6), (center_half, 2, 0.4), (2400, 2, 0.4),
                         (3100, deg, 0.35), (3100, deg, 0.25), (3100, deg, 0.2)):
        matched = reference[nearest(reference, pred)]
        use = ~held & (abs(lx - 3071.5) < half) & (abs(matched - pred) < tol)
        model = Polynomial.fit(km[use], 1e8 / matched[use], d)
        pred = 1e8 / model(km)
    test = held & (abs(matched - pred) < 0.2)
    wave = lambda px: 1e8 / model(kx(px))
    return wave, model, kx, {
        "comb_modes": int(k[-1] + 1), "comb_peaks_used": len(x),
        "fit_lines": int(use.sum()), "fit_rms_angstrom": rms(pred[use] - matched[use]),
        "withheld_lines": int(test.sum()), "withheld_rms_angstrom": rms(pred[test] - matched[test]),
        "x_range": [float(x[0]), float(x[-1])],
    }


def joint_comb_solution(ends, reference, deg=4):
    """One wavenumber-per-mode relation shared by every fibre, fitted to ThAr lines on all end fibres.

    ``ends`` holds, per ThAr-lit fibre, (comb peaks, ThAr line pixels, polynomial seed).
    Returns the relation, the per-fibre (peaks, mode numbers) on a common numbering, and QA.
    """
    numbered = []
    for comb, _, seed in ends:
        x, k = mode_numbers(comb)
        sigma = 1e8 / seed(x)
        if sigma[-1] > sigma[0]:
            k = k[-1] - k
        numbered.append((x, k, sigma))
    # Common numbering: the integer offset that best aligns each fibre's seed wavenumbers.
    x0, k0, s0 = numbered[0]
    order0 = np.argsort(s0)
    aligned, offsets = [], []
    for x, k, sigma in numbered:
        inside = (sigma > s0.min()) & (sigma < s0.max())
        k_ref = np.interp(sigma[inside], s0[order0], k0[order0])
        offset = int(np.round(np.median(k_ref - k[inside])))
        offsets.append(offset)
        aligned.append((x, k + offset))
    splines = [CubicSpline(x, k) if x[0] < x[-1] else CubicSpline(x[::-1], k[::-1]) for x, k in aligned]
    km, lam, pred, held, which = [], [], [], [], []
    for f, ((x, k), (_, lines, seed), kx) in enumerate(zip(aligned, ends, splines)):
        lx = lines[(lines > x.min()) & (lines < x.max())]
        km.append(kx(lx)); pred.append(seed(lx))
        held.append(np.arange(len(lx)) % 5 == 0); which.append(np.full(len(lx), f))
    km, pred, held, which = map(np.concatenate, (km, pred, held, which))
    centre = np.median(km)
    span = np.ptp(km) / 2
    for half, d, tol in ((0.4, 1, 0.6), (0.4, 2, 0.4), (0.7, 2, 0.4), (1.1, deg, 0.35),
                         (1.1, deg, 0.25), (1.1, deg, 0.2)):
        matched = reference[nearest(reference, pred)]
        use = ~held & (abs(km - centre) < half * span) & (abs(matched - pred) < tol)
        model = Polynomial.fit(km[use], 1e8 / matched[use], d)
        pred = 1e8 / model(km)
    test = held & (abs(matched - pred) < 0.2)
    per_fibre = [rms((pred - matched)[use & (which == f)]) for f in range(len(ends))]
    return model, aligned, {
        "fit_lines": int(use.sum()), "fit_rms_angstrom": rms(pred[use] - matched[use]),
        "withheld_lines": int(test.sum()), "withheld_rms_angstrom": rms(pred[test] - matched[test]),
        "per_fibre_rms_angstrom": per_fibre, "mode_offsets": offsets, "degree": deg,
    }
