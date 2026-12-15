"""Sky-subtraction and signal QA for one PypeIt 4MOST spec1d file, and a three-channel star plot."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Bright night-sky emission lines (air) per channel, for residual checks.
SKYLINES = {"blue": [4358.3, 5197.9, 5577.3], "green": [5577.3, 5889.95, 5895.9, 6300.3, 6363.8],
            "red": [7913.7, 8344.6, 8399.2, 8430.2, 8827.1, 8885.9]}


def air_to_vac(air):
    s2 = (1e4 / air) ** 2
    return air * (1 + 8.34254e-5 + 2.406147e-2 / (130 - s2) + 1.5998e-4 / (38.9 - s2))


def load(path):
    spectra = {}
    with fits.open(path) as hdus:
        for hdu in hdus[1:]:
            if "OPT_WAVE" not in getattr(hdu, "columns", fits.ColDefs([])).names:
                continue
            d = hdu.data
            spectra[int(hdu.header["MASKDEF_ID"])] = dict(
                name=str(hdu.header["MASKDEF_OBJNAME"]), wave=np.asarray(d["OPT_WAVE"], float),
                counts=np.asarray(d["OPT_COUNTS"], float), ivar=np.asarray(d["OPT_COUNTS_IVAR"], float),
                sky=np.asarray(d["OPT_COUNTS_SKY"], float), mask=np.asarray(d["OPT_MASK"], bool),
                box=np.asarray(d["BOX_COUNTS"], float))
    return spectra


def sky_residuals(spectra, lines):
    """Per-line median |residual| / sky peak over sky fibres, after removing a running continuum."""
    out = {}
    sky = [s for s in spectra.values() if s["name"].startswith("SKY")]
    for line in map(air_to_vac, lines):
        ratios, chis = [], []
        for s in sky:
            w = s["mask"] & (abs(s["wave"] - line) < 1.5)
            if w.sum() < 4 or s["sky"][w].max() <= 0:
                continue
            ratios.append(np.sum(np.abs(s["counts"][w])) / np.sum(s["sky"][w]))
            chis.append(np.sqrt(np.mean(s["counts"][w] ** 2 * s["ivar"][w])))
        if ratios:
            out[line] = (float(np.median(ratios)), float(np.median(chis)), len(ratios))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blue", type=Path)
    parser.add_argument("--green", type=Path)
    parser.add_argument("--red", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--fibres", type=int, nargs="*", default=[])
    args = parser.parse_args()
    channels = {c: load(p) for c, p in (("blue", args.blue), ("green", args.green), ("red", args.red)) if p}
    for c, spectra in channels.items():
        good = [s for s in spectra.values() if s["mask"].sum() > 1000]
        wave = np.concatenate([s["wave"][s["mask"]] for s in good])
        print(f"{c}: {len(spectra)} spectra, wavelength {wave.min():.0f}-{wave.max():.0f} A (vacuum)")
        snr = sorted(((np.nanmedian((s["counts"] * np.sqrt(s["ivar"]))[s["mask"]]), f) for f, s in spectra.items()
                      if not s["name"].startswith(("SKY", "UNUSED")) and s["mask"].sum() > 1000), reverse=True)
        print(f"   median S/N per pixel: brightest {snr[0][0]:.0f}, 10th {snr[9][0]:.0f}, 100th {snr[99][0]:.1f}")
        for line, (ratio, chi, n) in sky_residuals(spectra, SKYLINES[c]).items():
            print(f"   sky line {line:8.1f}: |residual|/sky {ratio:.3f}, rms chi {chi:.2f} ({n} sky fibres)")
    if args.plot:
        fibres = args.fibres
        fig, axes = plt.subplots(len(fibres), 1, figsize=(14, 3.2 * len(fibres)), squeeze=False)
        for ax, f in zip(axes[:, 0], fibres):
            for c, colour in (("blue", "tab:blue"), ("green", "tab:green"), ("red", "tab:red")):
                s = channels.get(c, {}).get(f)
                if s is None:
                    continue
                m = s["mask"]
                ax.plot(s["wave"][m], s["counts"][m], color=colour, lw=0.5)
                name = s["name"]
            ax.set_title(f"fibre {f}: {name}", fontsize=9)
            ax.set_ylabel("e- per pixel")
        axes[-1, 0].set_xlabel("vacuum wavelength (A)")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=80)


if __name__ == "__main__":
    main()
