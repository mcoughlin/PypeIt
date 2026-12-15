"""Relative flux response of each LRS channel of one exposure, from Gaia XP spectra of the stars in it."""
import argparse
import io
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.votable import parse, parse_single_table
import astropy.units as u

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
DATALINK = "https://gea.esac.esa.int/data-server/data"
XP_NM = np.arange(336., 1020.1, 2.)
# Telluric bands left out of the fit (nm).
TELLURIC = [(686, 697), (716, 735), (758, 772), (810, 835), (895, 990)]
BIN_NM = 5.


def gaia_cone(ra, dec, radius):
    q = ("SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag FROM gaiadr3.gaia_source "
         "WHERE has_xp_continuous='True' AND phot_g_mean_mag < 17.65 AND "
         f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius:.4f}))")
    r = requests.post(TAP, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="votable", QUERY=q), timeout=300)
    r.raise_for_status()
    return parse_single_table(io.BytesIO(r.content)).to_table(use_names_over_ids=True)


def xp_continuous(ids):
    """Raw XP_CONTINUOUS responses for some source IDs; empty if the server rejects even a single ID."""
    for attempt in range(2):
        try:
            r = requests.post(DATALINK, data=dict(RETRIEVAL_TYPE="XP_CONTINUOUS", ID=",".join(map(str, ids)),
                                                  FORMAT="votable", DATA_STRUCTURE="DATAMODEL_GAIA",
                                                  RELEASE="Gaia DR3"), timeout=300)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            time.sleep(3)
            continue
        if r.status_code < 500:
            r.raise_for_status()
            return [r.content]
        time.sleep(3)
    # The data server fails some multi-ID requests (HTTP 500 or a dropped connection) that succeed one ID at a time.
    if len(ids) == 1:
        print(f"Gaia XP unavailable for {ids[0]}", flush=True)
        return []
    half = len(ids) // 2
    return xp_continuous(ids[:half]) + xp_continuous(ids[half:])


def xp_sampled(ids):
    """Gaia XP spectra on XP_NM, sampled from the continuous coefficients with GaiaXPy."""
    import pandas as pd
    from gaiaxpy import calibrate
    out = {}
    for start in range(0, len(ids), 25):
        for content in xp_continuous(ids[start:start + 25]):
            for table in parse(io.BytesIO(content)).iter_tables():
                t = table.to_table(use_names_over_ids=True)
                frame = pd.DataFrame({c: list(t[c]) for c in t.colnames})
                sampled, grid = calibrate(frame, sampling=XP_NM, save_file=False, truncation=True)
                for row in sampled.itertuples(index=False):
                    out[int(row.source_id)] = np.asarray(row.flux, float)
    return out


def spectra(path):
    out = {}
    with fits.open(path) as hdus:
        for hdu in hdus[1:]:
            if "OPT_WAVE" not in getattr(hdu, "columns", fits.ColDefs([])).names:
                continue
            d = hdu.data
            out[int(hdu.header["MASKDEF_ID"])] = (np.asarray(d["OPT_WAVE"], float), np.asarray(d["OPT_COUNTS"], float),
                                                  np.asarray(d["OPT_COUNTS_IVAR"], float), np.asarray(d["OPT_MASK"], bool))
    return out


def binned(wave_a, counts, ivar, mask, edges_nm):
    """Mean e-/Angstrom in each bin and its fractional error."""
    dl = np.gradient(wave_a)
    per_a = counts / dl
    var = np.where(ivar > 0, 1 / np.where(ivar > 0, ivar, 1), np.inf) / dl**2
    idx = np.digitize(wave_a / 10., edges_nm) - 1
    good = mask & np.isfinite(per_a) & (ivar > 0)
    mean = np.full(len(edges_nm) - 1, np.nan)
    frac = np.full(len(edges_nm) - 1, np.nan)
    for b in range(len(edges_nm) - 1):
        w = good & (idx == b)
        if w.sum() < 0.6 * BIN_NM * 10 / np.median(dl):
            continue
        mean[b] = per_a[w].mean()
        frac[b] = np.sqrt(var[w].sum()) / w.sum() / abs(mean[b]) if mean[b] != 0 else np.inf
    return mean, frac


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Raw science file (for FIBINFO).")
    parser.add_argument("root", type=int, help="FIB_ROOT of the spectrograph (2 LRS-A, 3 LRS-B).")
    parser.add_argument("output", type=Path, help="Output .npz; QA .json and .png go next to it.")
    parser.add_argument("--blue", type=Path)
    parser.add_argument("--green", type=Path)
    parser.add_argument("--red", type=Path)
    args = parser.parse_args()
    channels = {c: spectra(p) for c, p in (("blue", args.blue), ("green", args.green), ("red", args.red)) if p}
    with fits.open(args.raw) as h:
        info = h["FIBINFO"].data
    info = info[(info["FIB_ROOT"] == args.root) & (info["FIB_USE"] == 1)]
    ra0, dec0 = np.median(info["OBJ_RA"]), np.median(info["OBJ_DEC"])
    gaia = gaia_cone(ra0, dec0, 1.4)
    fib = SkyCoord(info["OBJ_RA"] * u.deg, info["OBJ_DEC"] * u.deg)
    gc = SkyCoord(np.asarray(gaia["ra"]) * u.deg, np.asarray(gaia["dec"]) * u.deg)
    idx, sep, _ = fib.match_to_catalog_sky(gc)
    ok = sep < 1.5 * u.arcsec
    pairs = {int(info["FIB_ID"][i]): int(gaia["source_id"][idx[i]]) for i in np.flatnonzero(ok)}
    xp = xp_sampled(sorted(set(pairs.values())))
    print(f"{len(info)} target fibres, {ok.sum()} Gaia matches, {len(xp)} XP spectra", flush=True)

    edges = np.arange(380., 950.1, BIN_NM)
    centres = 0.5 * (edges[1:] + edges[:-1])
    keep_bin = ~np.any([(centres > a - BIN_NM / 2) & (centres < b + BIN_NM / 2) for a, b in TELLURIC], axis=0)
    xp_binned = {s: np.array([np.mean(f[(XP_NM >= a) & (XP_NM < b)]) for a, b in zip(edges[:-1], edges[1:])])
                 for s, f in xp.items()}
    names = list(channels)
    stars, ratios, errs = [], [], []
    for fibre, source in pairs.items():
        if source not in xp_binned:
            continue
        row_r = np.full((len(names), len(centres)), np.nan)
        row_e = np.full_like(row_r, np.nan)
        for k, c in enumerate(names):
            if fibre in channels[c]:
                mean, frac = binned(*channels[c][fibre], edges)
                row_r[k] = mean / xp_binned[source]
                row_e[k] = frac
        stars.append(fibre); ratios.append(row_r); errs.append(row_e)
    ratio = np.array(ratios)
    err = np.array(errs)
    usable = (ratio > 0) & (err < 0.05) & keep_bin[None, None, :]
    logr = np.where(usable, np.log(np.where(ratio > 0, ratio, 1)), np.nan)
    # log ratio = per-star scale + per-channel response; alternate medians.
    scale = np.zeros(len(stars))
    for _ in range(10):
        resp = np.nanmedian(logr - scale[:, None, None], axis=0)
        resid = logr - resp[None]
        scale = np.nanmedian(resid.reshape(len(stars), -1), axis=1)
        scale = np.where(np.isfinite(scale), scale, 0.)
    resid = logr - resp[None] - scale[:, None, None]
    star_rms = np.sqrt(np.nanmean(resid.reshape(len(stars), -1)**2, axis=1))
    good = np.isfinite(star_rms) & (np.sum(np.isfinite(resid.reshape(len(stars), -1)), axis=1) > 10)
    good &= star_rms < np.nanpercentile(star_rms[good], 80)
    resp = np.nanmedian(logr[good] - scale[good, None, None], axis=0)
    half = np.arange(good.sum()) % 2 == 0
    a = np.nanmedian((logr[good] - scale[good, None, None])[half], axis=0)
    b = np.nanmedian((logr[good] - scale[good, None, None])[~half], axis=0)
    qa = {"target_fibres": int(len(info)), "gaia_matches": int(ok.sum()), "stars_used": int(good.sum()),
          "per_star_rms_median": float(np.nanmedian(star_rms[good])),
          "split_half_rms": {c: float(np.sqrt(np.nanmean((a[k] - b[k])**2)) / np.sqrt(2)) for k, c in enumerate(names)},
          "channels": names}
    print(json.dumps(qa, indent=1), flush=True)
    np.savez(args.output, centres_nm=centres, log_response=resp, channels=np.array(names),
             stars=np.array(stars)[good], scale=scale[good])
    args.output.with_suffix(".json").write_text(json.dumps(qa, indent=2))
    fig, ax = plt.subplots(figsize=(12, 4))
    for k, c in enumerate(names):
        for i in np.flatnonzero(good)[:60]:
            ax.plot(centres, np.exp(logr[i, k] - scale[i]), ".", color="0.8", ms=2)
        ax.plot(centres, np.exp(resp[k]), "-o", ms=3, color={"blue": "C0", "green": "C2", "red": "C3"}[c], label=c)
    ax.set_yscale("log"); ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("e-/A per (W m-2 nm-1)")
    ax.legend(); fig.tight_layout(); fig.savefig(args.output.with_suffix(".png"), dpi=80)


if __name__ == "__main__":
    main()
