"""ThAr + Fabry-Perot air-wavelength solution for one extracted 4MOST LRS detector."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pypeit
from numpy.polynomial import Chebyshev

from qmost_extract import DOMAIN, centroids, nearest, rms  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comb_model import joint_comb_solution  # noqa: E402

LISTS = Path(pypeit.__file__).resolve().parent / "data/arc_lines/lists"
# Nominal LRS arm coverage in air, padded.
RANGES = {"BLUE": (3600., 5650.), "GREEN": (5150., 7300.), "RED": (6800., 9600.)}


def vac_to_air(vacuum):
    sigma2 = (1e4 / vacuum)**2
    return vacuum / (1 + 1e-8 * (8342.13 + 2406030 / (130 - sigma2) + 15997 / (38.9 - sigma2)))


def thar_air(arm):
    name = "ThAr_XSHOOTER_VIS_lines.dat" if arm == "RED" else "ThAr_XSHOOTER_UVB_lines.dat"
    wave, amp = np.loadtxt(LISTS / name, delimiter="|", skiprows=1, usecols=(1, 5), unpack=True)
    air = vac_to_air(wave)
    lo, hi = RANGES[arm]
    keep = (air > lo) & (air < hi)
    return air[keep], amp[keep]


def arc_lines(spec, nmax=240):
    x, _, props = centroids(spec, 0, 4, True)
    prom = props["prominences"]
    noise = 1.4826 * np.median(abs(np.diff(spec))) / np.sqrt(2)
    keep = (x > 30) & (x < len(spec) - 30) & (prom > 10 * noise)
    x, prom = x[keep], prom[keep]
    # The brightest lines in each sixth of the detector, so the edges are constrained too.
    segment = np.minimum((x / len(spec) * 6).astype(int), 5)
    chosen = np.concatenate([np.flatnonzero(segment == s)[np.argsort(prom[segment == s])[::-1][:nmax // 6]]
                             for s in range(6)])
    return np.sort(x[chosen]), prom


def hough_seed(x, ref, lo, hi):
    """Grid search over linear dispersion and curvature for the most line coincidences."""
    u = (x - 3071.5) / 3071.5
    span = hi - lo
    best = (0, None)
    for sign in (1, -1):
        for disp in np.arange(0.26, 0.46, 0.001):
            c1 = sign * disp * 3071.5
            for c2 in np.arange(-40, 41, 2.0):
                pred = c1 * u + c2 * (2 * u**2 - 1)
                diff = (ref[None, :] - pred[:, None]).ravel()
                diff = diff[(diff > lo - 200) & (diff < hi + 200)]
                hist, edges = np.histogram(diff, bins=np.arange(lo - 200, hi + 200, 0.8))
                k = np.argmax(hist)
                if hist[k] > best[0]:
                    best = (hist[k], (edges[k] + 0.4, c1, c2))
    c0, c1, c2 = best[1]
    return Chebyshev([c0, c1, c2], domain=DOMAIN), int(best[0])


def refine_seed(x, reference, seed):
    """Fine grid over curvature, cubic term and dispersion, holding the central wavelength fixed."""
    u = (x - 3071.5) / 3071.5
    centre = seed(3071.5)
    c1_0 = seed.coef[1]
    basis = np.stack([np.ones_like(u), u, 2 * u**2 - 1, 4 * u**3 - 3 * u])
    best = (-1, None)
    for c2 in np.arange(-40, 40.5, 1.0):
        for c3 in np.arange(-15, 15.5, 0.5):
            for c1 in c1_0 + np.arange(-6, 6.5, 1.0):
                pred = (centre + c2) + c1 * basis[1] + c2 * basis[2] + c3 * basis[3]
                score = np.count_nonzero(abs(reference[nearest(reference, pred)] - pred) < 0.6)
                if score > best[0]:
                    best = (score, (centre + c2, c1, c2, c3))
    return Chebyshev(best[1], domain=DOMAIN), best[0]


def fit_arc(spec, repeat, reference, seed):
    x, _ = arc_lines(spec)
    held = np.arange(len(x)) % 5 == 0
    model = seed
    # The refined seed is good to ~0.6 A everywhere, so every line takes part from the start.
    for half, order, tolerance in ((3100, 3, 0.8), (3100, 4, 0.5), (3100, 4, 0.35), (3100, 4, 0.25)):
        prediction = model(x)
        matched = reference[nearest(reference, prediction)]
        use = ~held & (abs(x - 3071.5) < half) & (abs(matched - prediction) < tolerance)
        model = Chebyshev.fit(x[use], matched[use], order, domain=DOMAIN)
    repeat_x, _ = arc_lines(repeat)
    repeat_match = repeat_x[nearest(repeat_x, x)]
    test = held & (abs(matched - model(x)) < 0.3) & (abs(repeat_match - x) < 0.6)
    if use.sum() < 40 or test.sum() < 8:
        raise ValueError(f"Insufficient ThAr matches: fit {use.sum()} test {test.sum()}")
    return model, {
        "fit_lines": int(use.sum()),
        "fit_rms_angstrom": rms(model(x[use]) - matched[use]),
        "withheld_repeat_lines": int(test.sum()),
        "withheld_repeat_rms_angstrom": rms(model(repeat_match[test]) - matched[test]),
    }


def track_comb(peaks, reference, start, indices):
    """Follow each comb mode from fibre to fibre; fibres without a comb are stepped over."""
    state = start.copy()
    slope = np.zeros_like(state)
    measured = np.full((len(peaks), len(reference)), np.nan)
    spacing = abs(np.gradient(reference))
    for i in indices:
        candidates = peaks[i]
        estimate = state + slope
        if len(candidates) < 50:
            continue
        selected = candidates[nearest(candidates, estimate)]
        keep = abs(selected - estimate) < np.minimum(2.7, 0.3 * spacing)
        if keep.sum() < 200:
            continue
        shift = Chebyshev.fit(reference[keep], (selected - reference)[keep], 4, domain=DOMAIN)
        prediction = reference + shift(reference)
        keep &= abs(selected - prediction) < np.minimum(1.35, 0.15 * spacing)
        if keep.sum() < 200:
            continue
        measured[i, keep] = selected[keep]
        update = np.where(keep, selected, prediction)
        slope = np.clip(0.65 * slope + 0.35 * (update - state), -1, 1)
        state = update
    return measured


COMB_FLOOR = {"BLUE": 0.25, "GREEN": 0.08, "RED": 0.08}
# Blue needs a higher-order pixel-to-wavelength map: ThAr alone improves from degree 4 to 6.
PIXEL_DEGREE = {"BLUE": 9, "GREEN": 7, "RED": 5}


def comb_peaks(row, distance, floor=0.25):
    """Comb centroids where the comb is at least ``floor`` of its typical strength."""
    x, _, props = centroids(row, 60, distance, True)
    prom = props["prominences"]
    local = np.array([np.median(prom[abs(x - c) < 150]) for c in x])
    return x[(prom > 0.4 * local) & (local > floor * np.median(prom))]


def transfer(arc, arc_repeat, simufp, facilityfp, reference, seeds, lit, science, distance, floor, degree):
    """Shared etalon wavelengths from all ThAr-lit fibres, carried to every fibre along the comb."""
    left, right = lit[0], lit[-1]
    polynomials, poly_qa = {}, {}
    for end, seed in zip((left, right), seeds):
        polynomials[end], poly_qa[int(end)] = fit_arc(arc[end], arc_repeat[end], reference, seed)
    ends, used = [], []
    for fibre in lit:
        try:
            if fibre not in polynomials:
                nearer = left if abs(fibre - left) < abs(fibre - right) else right
                polynomials[fibre] = fit_arc(arc[fibre], arc_repeat[fibre], reference, polynomials[nearer])[0]
        except ValueError:
            continue
        ends.append((comb_peaks(simufp[fibre], distance, floor), arc_lines(arc[fibre])[0], polynomials[fibre]))
        used.append(int(fibre))
    if used[0] != left or used[-1] != right:
        raise ValueError("ThAr fit failed on an outermost fibre")
    model, aligned, joint_qa = joint_comb_solution(ends, reference)
    (xl, kl), (xr, kr) = aligned[0], aligned[-1]
    common = np.intersect1d(kl, kr)
    left_of, right_of = dict(zip(kl, xl)), dict(zip(kr, xr))
    modes = np.array(sorted(common, key=left_of.get))
    comb = np.array([left_of[k] for k in modes])
    right_comb = np.array([right_of[k] for k in modes])
    comb_air = 1e8 / model(modes)
    peaks = [comb_peaks(row, distance, floor) for row in facilityfp]
    forward = track_comb(peaks, comb, comb, range(left, science[1]))
    reverse = track_comb(peaks, comb, right_comb, range(right, science[0] - 1, -1))
    pixel = np.arange(facilityfp.shape[1])
    wavelength = np.full((science[1] - science[0], len(pixel)), np.nan, np.float32)
    compare, counts, heldout, fibre_rms = [], [], [], []
    for i in range(*science):
        both = np.isfinite(forward[i]) & np.isfinite(reverse[i])
        difference = abs(forward[i] - reverse[i])
        compare.extend(difference[both])
        keep = both & (difference < 0.5)
        centers, air = forward[i, keep], comb_air[keep]
        counts.append(int(keep.sum()))
        if keep.sum() < 50:
            fibre_rms.append(float("nan"))
            continue
        test = np.arange(len(centers)) % 5 == 0
        fit = Chebyshev.fit(centers[~test], air[~test], degree, domain=DOMAIN)
        heldout.extend(fit(centers[test]) - air[test])
        fibre_rms.append(rms(fit(centers[test]) - air[test]))
        fit = Chebyshev.fit(centers, air, degree, domain=DOMAIN)
        inside = (pixel >= centers.min()) & (pixel <= centers.max())
        wavelength[i - science[0], inside] = fit(pixel[inside])
    # Dead fibres take the mean of their nearest calibrated neighbours.
    dead = np.flatnonzero(~np.isfinite(wavelength).any(axis=1))
    alive = np.setdiff1d(np.arange(len(wavelength)), dead)
    for j in dead:
        below, above = alive[alive < j], alive[alive > j]
        nb = ([below[-1]] if len(below) else []) + ([above[0]] if len(above) else [])
        wavelength[j] = np.mean(wavelength[nb], axis=0)
    return wavelength, {
        "neighbour_wavelength_fibres": (dead + science[0]).tolist(),
        "thar_polynomial_ends": poly_qa, "thar_fibres": used, "joint_etalon": joint_qa,
        "etalon_common_modes": int(len(common)),
        "etalon_bidirectional_max_disagreement_pixel": float(np.max(compare)),
        "etalon_modes_per_fibre_min_median_max": [min(counts), float(np.median(counts)), max(counts)],
        "etalon_heldout_rms_angstrom": rms(heldout),
        "per_fibre_modes": counts, "per_fibre_heldout_rms_angstrom": fibre_rms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=tuple(RANGES))
    parser.add_argument("extractions", type=Path)
    parser.add_argument("output", type=Path, help="Output .npy; QA goes next to it as .json.")
    parser.add_argument("--science", type=int, nargs=2, default=(5, 816))
    parser.add_argument("--comb-distance", type=int, default=4)
    args = parser.parse_args()
    with np.load(args.extractions) as h:
        arc, repeat = h["arc"][:2]
        simufp, facilityfp = h["simufp"][0], h["facilityfp"][0]
    lit = np.flatnonzero(np.nanpercentile(arc, 99, axis=1) > 5 * np.nanmedian(np.nanpercentile(arc, 99, axis=1)))
    ends = (int(lit[lit < args.science[0]][0]), int(lit[lit >= args.science[1]][-1]))
    print("ThAr-lit traces", lit.tolist(), "ends", ends, flush=True)
    reference, _ = thar_air(args.arm)
    lo, hi = RANGES[args.arm]
    seeds = []
    for end in ends:
        x, _ = arc_lines(arc[end])
        seed, votes = hough_seed(x, reference, lo, hi)
        seed, score = refine_seed(x, reference, seed)
        print("seed", end, len(x), "lines", votes, "votes", score, "within 0.6 A", seed.coef.round(3), flush=True)
        seeds.append(seed)
    wavelength, qa = transfer(arc, repeat, simufp, facilityfp, np.sort(reference), seeds, lit,
                              args.science, args.comb_distance, COMB_FLOOR[args.arm],
                              PIXEL_DEGREE[args.arm])
    qa.update(arm=args.arm, thar_lit_traces=lit.tolist(), ends=list(ends),
              seed_coefficients=[s.coef.tolist() for s in seeds],
              air_min_max=[float(np.nanmin(wavelength)), float(np.nanmax(wavelength))])
    np.save(args.output, wavelength)
    args.output.with_suffix(".json").write_text(json.dumps(qa, indent=2))
    print(json.dumps(qa, indent=2))


if __name__ == "__main__":
    main()
