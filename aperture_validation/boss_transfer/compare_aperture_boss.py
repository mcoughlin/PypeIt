"""Check the frozen 4MOST grey aperture correction against BOSS on common samples."""

import argparse
import json
from pathlib import Path
import re

from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
from astropy.utils import iers
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d, median_filter

from pypeit.core.wave import airtovac


ANCHOR = (844., 886.)
RED = (924., 930.)
STEP = .05
SAMPLES_PER_BIN = 20
CENTERS = np.arange(840.5, 934.)
GRID = (CENTERS[:, None] + STEP * (np.arange(SAMPLES_PER_BIN) - 9.5)).ravel()
FACTOR = 1.013349531169947


def band(wave, bounds):
    return (wave >= bounds[0]) & (wave < bounds[1])


def sample(wave, values, good, native_fwhm, common_fwhm):
    """Interpolate between valid neighbors then match resolution without crossing masks."""
    left = np.clip(np.searchsorted(wave, GRID) - 1, 0, len(wave) - 2)
    right = left + 1
    use = (GRID >= wave[0]) & (GRID <= wave[-1]) & good[left] & good[right]
    interpolated = np.interp(GRID, wave, values)
    sigma = np.sqrt(max(0., common_fwhm**2 - native_fwhm**2)) / (2.35482 * STEP)
    numerator = np.where(use, interpolated, 0.)
    if sigma > .01:
        coverage = gaussian_filter1d(use.astype(float), sigma)
        numerator = gaussian_filter1d(numerator, sigma)
    else:
        coverage = use.astype(float)
    return np.divide(numerator, coverage, out=np.full_like(numerator, np.nan), where=coverage > .72)


def common_bins(before, after, boss):
    spectra = np.asarray([before, after, boss]).reshape(3, CENTERS.size, SAMPLES_PER_BIN)
    shared = np.all(np.isfinite(spectra), axis=0)
    count = shared.sum(axis=1)
    bins = np.divide(np.where(shared, spectra, 0.).sum(axis=2), count[None, :],
                     out=np.full((3, CENTERS.size), np.nan), where=count[None, :] >= 10)
    return bins, count


def normalized_residual(spectra, count):
    anchor = band(CENTERS, ANCHOR) & (count >= 10)
    red = band(CENTERS, RED) & (count >= 10)
    if anchor.sum() < 17 or red.sum() < 4:
        return None
    anchors = spectra[:, anchor].sum(axis=1)
    red_flux = spectra[:, red].sum(axis=1)
    if np.min(anchors) <= 0 or red_flux[-1] <= 0 or np.any(spectra[-1, red] <= 0):
        return None
    profile = spectra[:, red] / anchors[:, None]
    integrated = 100. * ((red_flux[:2] / anchors[:2]) / (red_flux[2] / anchors[2]) - 1.)
    residual = 100. * (profile[:2] / profile[2] - 1.)
    return {'anchor_bins': int(anchor.sum()), 'red_centers_nm': CENTERS[red].tolist(),
            'red_common_samples_per_bin': count[red].tolist(), 'integrated_percent': integrated.tolist(),
            'by_bin_percent': residual.tolist()}


def boss_inputs(path, velocity):
    with fits.open(path) as source:
        t = source['COADD'].data
        wave = 10**t['LOGLAM'].astype(float) / 10. / (1. + velocity / 299792.458)
        flux = t['FLUX'].astype(float)
        ivar = t['IVAR'].astype(float)
        good = (ivar > 0) & (t['OR_MASK'] == 0) & np.isfinite(flux)
        width = 2.35482 * t['WDISP'] * np.gradient(wave)
        fwhm = np.median(width[band(wave, (890., 940.)) & (width > 0)])
    return wave, flux, good, float(fwhm)


def reference_file(match_file, location):
    candidate = Path(location)
    return candidate if candidate.is_absolute() or candidate.is_file() else match_file.parent / candidate


def measure(spec1d, log, pilot, match_file, variables):
    factors = {int(fid): float(value) for fid, value in re.findall(
        r'4MOST aperture calibration fiber (\d+): ([0-9.eE+-]+)', log.read_text())}
    if len(factors) == 0:
        raise ValueError('The run log must contain the applied native scale factors.')
    source = json.loads(match_file.read_text())
    stars, excluded = [], []
    with fits.open(spec1d) as native, fits.open(pilot) as atmosphere:
        if not np.isclose(native[0].header['APERSCL'], FACTOR, rtol=1e-12, atol=0.):
            raise ValueError('The exposure was not run with the frozen training scale.')
        spectra = {h.header['MASKDEF_ID']: h.data for h in native if 'MASKDEF_ID' in h.header}
        if len(spectra) != 811 or not set(factors) <= set(spectra):
            raise ValueError('The run did not preserve 811 fiber spectra.')
        table = atmosphere['FIBINFO'].data
        by_id = {int(row['FIB_ID']): i for i, row in enumerate(table)}
        mid = Time(atmosphere[0].header['DATE-OBS'], scale='utc')
        mid += atmosphere[0].header['EXPTIME'] / 2. * u.s
        site = EarthLocation.from_geodetic(-70.404 * u.deg, -24.627 * u.deg, 2635 * u.m)
        for match in source['references']:
            fid = match['fibre_id']
            if fid not in spectra or match['separation_arcsec'] > 2. or match['z_warning'] != 0:
                excluded.append({'fibre': fid, 'reason': 'missing spectrum or failed catalogue quality'})
                continue
            boss_file = reference_file(match_file, match['file'])
            with fits.open(boss_file) as h:
                info = h['SPALL'].data[0]
                flagged = variables.get(str(info['GAIA_ID']), 'UNKNOWN') == 'VARIABLE'
                flagged |= 'cepheid' in str(info['FIRSTCARTON']).lower() or match['subclass'] == 'CV'
            if flagged or match['snr_red'] < 10.:
                excluded.append({'fibre': fid, 'reason': 'variable or BOSS red S/N below 10'})
                continue
            p = spectra[fid]
            factor = factors.get(fid, 1.)
            monotonic = np.isfinite(p['OPT_WAVE']) & (p['OPT_WAVE'] > 0)
            wave = p['OPT_WAVE'][monotonic].astype(float) / 10.
            if np.any(np.diff(wave) <= 0):
                raise ValueError(f'Non-monotonic wavelength for fiber {fid}.')
            post = p['OPT_COUNTS'][monotonic].astype(float)
            # The branch applies one grey scale after extraction. Undo its
            # exact logged factor to recover the native comparison spectrum.
            before = post / factor
            counts_sky = p['OPT_COUNTS_SKY'][monotonic].astype(float) / factor
            ivar = p['OPT_COUNTS_IVAR'][monotonic].astype(float) * factor**2
            good = p['OPT_MASK'][monotonic] & (ivar > 0.) & np.isfinite(post)
            line = counts_sky - median_filter(counts_sky, size=61)
            veto = binary_dilation(line > np.percentile(line[good], 95))
            spike = before - median_filter(before, size=9)
            veto |= binary_dilation(spike * np.sqrt(np.maximum(0., ivar)) > 8., iterations=3)
            i = by_id[fid]
            wave_air = atmosphere['WAVE_AIR'].data[i].astype(float)
            trans = atmosphere['RED_TRANS'].data[i].astype(float)
            valid = np.isfinite(wave_air) & np.isfinite(trans)
            vac = airtovac(wave_air[valid] * u.AA).value / 10.
            # The archived model is red-only. Use the raw continuum in the
            # normalization band, as in the independent BOSS response tests.
            transmission = np.interp(wave, vac, trans[valid], left=0., right=0.)
            transmission[wave < 890.] = 1.
            row = table[i]
            star = SkyCoord(row['OBJ_RA'] * u.deg, row['OBJ_DEC'] * u.deg)
            velocity = star.radial_velocity_correction('heliocentric', obstime=mid, location=site)
            bw, bf, bg, boss_fwhm = boss_inputs(boss_file, velocity.to_value(u.km/u.s))
            common_fwhm = max(.55, boss_fwhm)
            boss = sample(bw, bf, bg, boss_fwhm, common_fwhm)
            wave_width = np.gradient(wave)
            results = {}
            for floor in (.85, .90):
                usable = good & ~veto & (transmission >= floor)
                scale = wave * wave_width * np.maximum(transmission, .01)
                preb = sample(wave, before / scale, usable, .12, common_fwhm)
                postb = sample(wave, post / scale, usable, .12, common_fwhm)
                bins, count = common_bins(preb, postb, boss)
                results[str(floor)] = normalized_residual(bins, count)
            if results['0.85'] is None:
                excluded.append({'fibre': fid, 'aperture_scaled': fid in factors,
                                 'reason': 'insufficient common anchor or red samples'})
            else:
                stars.append({'fibre': fid, 'slit': match['slit_position'], 'correction': factor,
                              'aperture_scaled': fid in factors, 'boss_snr_red': match['snr_red'],
                              'boss_sas_url': match['sas_url'], 'metrics': results})

    summaries = {}
    for floor in ('0.85', '0.9'):
        summaries[floor] = {}
        for name in ('all_usable', 'aperture_scaled'):
            use = [s['metrics'][floor] for s in stars if s['metrics'][floor] is not None
                   and (name == 'all_usable' or s['aperture_scaled'])]
            pairs = np.array([s['integrated_percent'] for s in use])
            summaries[floor][name] = {'n': len(use)}
            if len(use) > 0:
                summaries[floor][name].update({
                    'median_percent': np.median(pairs, axis=0).tolist(),
                    'median_absolute_percent': np.median(abs(pairs), axis=0).tolist(),
                    'max_integrated_change_pp': float(np.max(abs(np.diff(pairs, axis=1)))),
                    'max_bin_change_pp': max(float(np.max(abs(np.diff(s['by_bin_percent'], axis=0)))) for s in use)
                })
    return {'ob': source['exposure']['ob_id'], 'exposure_url': source['exposure']['access_url'],
            'n_aperture_scaled_total': len(factors), 'n_matched_candidates': len(source['references']),
            'n_matched_aperture_scaled_before_quality_cuts': len({s['fibre_id'] for s in source['references']} & set(factors)),
            'fitted_scale': FACTOR, 'anchor_nm': ANCHOR, 'test_nm': RED,
            'summaries': summaries, 'stars': stars, 'excluded': excluded}


def draw(runs, path):
    fig, panels = plt.subplots(1, len(runs), figsize=(9.4, 3.9), sharex=True, sharey=True, layout='constrained')
    all_residuals = [s['metrics']['0.85']['integrated_percent'][0] for r in runs for s in r['stars']]
    low, high = min([-3, *all_residuals]), max([3, *all_residuals])
    for ax, run in zip(np.atleast_1d(panels), runs):
        ax.plot([low, high], [low, high], color='.6', lw=1.)
        for use in (False, True):
            pairs = [s['metrics']['0.85']['integrated_percent'] for s in run['stars'] if use == s['aperture_scaled']]
            if len(pairs):
                x, y = np.asarray(pairs).T
                ax.scatter(x, y, color='#176e80' if use else '.65', s=24,
                           label='Aperture scaled' if use else 'Outside selection')
        ax.legend(frameon=False, fontsize=8)
        ax.set(title=f'OB {run["ob"]}', xlabel='Native residual (%)')
    panels[0].set_ylabel('Aperture-mode residual (%)')
    fig.suptitle('BOSS residuals at 924–930 nm · separate 844–886 nm normalization')
    fig.savefig(path, dpi=175)


if __name__ == '__main__':
    iers.conf.auto_download = False
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', nargs=4, type=Path, action='append', required=True,
                        metavar=('SPEC1D', 'RUN_LOG', 'PILOT_FITS', 'MATCHES'))
    parser.add_argument('--variability', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    variables = json.loads(args.variability.read_text())
    results = [measure(*group, variables) for group in args.dataset]
    args.output.with_suffix('.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    draw(results, args.output.with_suffix('.png'))
    print(json.dumps([{k: v for k, v in r.items() if k not in ('stars', 'excluded')} for r in results], indent=2))
