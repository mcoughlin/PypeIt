"""Trace and extract every calibration and science frame of one 4MOST LRS detector."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.signal import peak_widths

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qmost_extract import DOMAIN, centroids, extract, nearest  # noqa: E402
from qmost_arm import prepare  # noqa: E402

# Traces seen in a lamp flat, calibration fibres included.
EXPECTED = {'CCDLRA': 823, 'CCDLRB': 822}


def seeds_with_gaps(profile, expected):
    """Fibre centres at the reference column; faint fibres missing from a block fill its widest gaps."""
    centers, _, _ = centroids(profile, 70, 4)
    deficit = expected - len(centers)
    if deficit <= 0:
        return centers, np.array([], int)
    pitch = np.median(np.diff(centers))
    gaps = np.diff(centers) / pitch
    inside = np.flatnonzero((gaps > 1.6) & (gaps < 2.4))
    fill = inside[np.argsort(-gaps[inside])][:deficit]
    added = [0.5 * (centers[i] + centers[i + 1]) for i in fill]
    seeds = np.sort(np.r_[centers, added])
    return seeds, np.flatnonzero(np.isin(seeds, added))


def trace_flat(flat, expected, xref=1536):
    seeds, inserted = seeds_with_gaps(np.median(flat[:, xref - 32:xref + 32], axis=1), expected)
    if len(seeds) != expected:
        raise ValueError(f"Expected {expected} traces, measured {len(seeds)}")
    xgrid = np.arange(8, flat.shape[1], 16)
    ref = np.argmin(abs(xgrid - xref))
    measured = np.full((len(seeds), len(xgrid)), np.nan)
    widths = measured.copy()
    for indices in (range(ref, len(xgrid)), range(ref, -1, -1)):
        previous = seeds.copy()
        slope = np.zeros_like(previous)
        for k in indices:
            x = xgrid[k]
            profile = np.median(flat[:, x - 6:x + 7], axis=1)
            centers, peaks, props = centroids(profile, 15, 4)
            width = peak_widths(profile, peaks, rel_height=0.5, prominence_data=(
                props["prominences"], props["left_bases"], props["right_bases"]))[0]
            predicted = previous + slope
            match = nearest(centers, predicted)
            update = centers[match]
            valid = (abs(update - predicted) < 2.2) & (width[match] > 1.4) & (width[match] < 6)
            measured[valid, k] = update[valid]
            widths[valid, k] = width[match][valid]
            previous, slope = (np.where(valid, update, predicted),
                               np.where(valid, 0.8 * slope + 0.2 * (update - previous), slope))
    pixels = np.arange(flat.shape[1])
    traces = np.full((len(seeds), len(pixels)), np.nan)
    sigmas = np.full_like(traces, 2.8 / 2.35482)
    jitter = np.full(len(seeds), np.nan)
    for i, (center, width) in enumerate(zip(measured, widths)):
        valid = np.isfinite(center) & (xgrid >= 400) & (xgrid <= 5750)
        if valid.sum() < 250:
            continue
        for _ in range(4):
            model = Chebyshev.fit(xgrid[valid], center[valid], 5, domain=DOMAIN)
            valid &= abs(center - model(xgrid)) < 0.6
        traces[i] = model(pixels)
        jitter[i] = float(np.std((center - model(xgrid))[valid]))
        sigmas[i] = np.clip(Chebyshev.fit(xgrid[valid], width[valid], 3, domain=DOMAIN)(pixels),
                            2.2, 3.6) / 2.35482
    # Faint fibres, and traces that wander, follow their neighbours' mean shape from the reference column.
    lost = np.flatnonzero(np.isnan(traces[:, 0]) | (jitter > 0.1) | np.isin(np.arange(len(seeds)), inserted))
    for i in lost:
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(seeds) and j not in lost]
        shape = np.mean([traces[j] - traces[j, xref] for j in nb], axis=0)
        traces[i] = seeds[i] + shape
        sigmas[i] = np.mean([sigmas[j] for j in nb], axis=0)
    if np.min(np.diff(traces, axis=0)) <= 5:
        raise ValueError("Traces must be ordered and more than five pixels apart")
    return traces, sigmas, jitter, {"inserted_seeds": inserted.tolist(), "neighbour_traces": lost.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("BLUE", "GREEN", "RED"))
    parser.add_argument("detector", choices=("CCDLRA", "CCDLRB"))
    parser.add_argument("data", type=Path, help="Directory with manifest.csv and raw/.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.data / "manifest.csv").open() as stream:
        manifest = list(csv.DictReader(stream))

    def paths(role):
        return [args.data / "raw" / f"{r['dp_id']}.fits.fz" for r in manifest if r["role"] == role]

    def read(path):
        return prepare(path, args.detector, args.arm)[0]

    biases = [read(p) for p in paths("bias")]
    master = np.median(biases, axis=0)
    del biases
    ref = read(paths("day")[0]) - master
    trace, width, jitter, trace_qa = trace_flat(ref, EXPECTED[args.detector])
    print("trace", trace.shape, np.nanmedian(jitter), trace_qa, flush=True)
    spatial = np.rint(trace).astype(int)
    pixels = np.arange(trace.shape[1])

    def extracted(path, image=None, flat=False):
        if image is None:
            image = read(path) - master
        flux = extract(image, trace, width)
        if flat:
            bright = np.zeros(flux.shape, bool)
            for offset in range(-2, 3):
                bright |= image[spatial + offset, pixels] >= 45000
            flux[bright] = np.nan
        print("extracted", path.name, flush=True)
        return flux

    x = {"day": np.stack([extracted(p, ref if i == 0 else None, flat=True)
                          for i, p in enumerate(paths("day"))])}
    del ref
    for role in ("arc", "simufp", "facilityfp", "twilight", "science"):
        x[role] = np.stack([extracted(p, flat=role == "twilight") for p in paths(role)])
    x.update(trace=trace, width=width, jitter=jitter)
    np.savez(args.output, **x)


if __name__ == "__main__":
    main()
