"""Check an arm's wavelengths against night-sky emission and twilight solar absorption lines."""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

SKY = {"GREEN": [5577.339, 5889.951, 5895.924, 6300.304, 6363.776, 6863.955, 6923.220, 6948.936]}
SOLAR = [3933.663, 3968.468, 4101.735, 4226.728, 4340.463, 4383.545, 4404.750, 4861.325, 5167.322,
         5172.684, 5183.604, 5269.537, 5328.039, 5889.951, 5895.924, 6122.217, 6162.173, 6439.075,
         6494.980, 6562.797]


def centroid(grid, flux, line, sign, half=2.0):
    """Parabolic peak (sign=+1) or trough (sign=-1) centre within ``half`` Angstrom of ``line``."""
    w = abs(grid - line) < half
    if w.sum() < 5 or not np.all(np.isfinite(flux[w])):
        return np.nan
    i = np.flatnonzero(w)[np.argmax(sign * flux[w])]
    a, b, c = sign * flux[i - 1:i + 2]
    curv = a - 2 * b + c
    return grid[i] + 0.5 * (a - c) / curv * (grid[1] - grid[0]) if curv < 0 else np.nan


def stack(wave, flux, rows, grid):
    out = [np.interp(grid, wave[r], flux[r], left=np.nan, right=np.nan) for r in rows
           if np.isfinite(wave[r]).sum() > 1000]
    return np.nanmedian(out, axis=0), out


arm, npz, wavefile, raw = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
wave = np.load(wavefile).astype(float)
with np.load(npz) as h:
    sci = h["science"][0][5:816]
    tw = np.nanmean(h["twilight"], axis=0)[5:816]
with fits.open(raw) as h:
    t = h["FIBINFO"].data.copy()
t = t[t["FIB_ROOT"] == 3]
t = t[np.argsort(t["SLIT_POS"])]
t = t[t["SLIT_POS"] != 732]
for r in range(len(wave)):
    ok = np.isfinite(wave[r])
    if ok.sum() and wave[r][ok][0] > wave[r][ok][-1]:
        wave[r] = wave[r][::-1]; sci[r] = sci[r][::-1]; tw[r] = tw[r][::-1]
grid = np.arange(np.nanmin(wave), np.nanmax(wave), 0.05)
if arm in SKY:
    sky_rows = np.flatnonzero(t["FIB_USE"] == 3)
    med, each = stack(wave, sci, sky_rows, grid)
    print(f"{arm} night sky ({len(sky_rows)} sky fibres): line, offset Angstrom, fibre scatter")
    for line in SKY[arm]:
        c = centroid(grid, med, line, +1)
        per = [centroid(grid, e, line, +1) for e in each]
        print(f"   {line:9.3f}  {c - line:+.3f}  {np.nanstd(per):.3f} ({np.isfinite(per).sum()})")
med, each = stack(wave, tw, range(len(wave)), grid)
print(f"{arm} twilight solar lines (all fibres): line, offset Angstrom, fibre scatter")
offs = []
for line in SOLAR:
    if not (grid[0] + 5 < line < grid[-1] - 5):
        continue
    c = centroid(grid, med, line, -1, 1.5)
    per = np.array([centroid(grid, e, line, -1, 1.5) for e in each])
    offs.append(c - line)
    print(f"   {line:9.3f}  {c - line:+.3f}  {np.nanstd(per - np.nanmedian(per)):.3f} ({np.isfinite(per).sum()})")
print("   median offset %.3f, rms %.3f" % (np.nanmedian(offs), np.nanstd(offs)))
