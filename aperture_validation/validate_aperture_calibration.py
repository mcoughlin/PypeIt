"""Score a frozen 4MOST aperture calibration against the held-out wide sums."""

import argparse
import json
from pathlib import Path

from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np


def extract_factors(baseline, corrected, expected):
    """Check native spec1d invariants and recover each injected grey scale."""
    factors = {}
    with fits.open(baseline) as before, fits.open(corrected) as after:
        if not np.isclose(after[0].header['APERSCL'], expected, rtol=1e-12):
            raise ValueError('The held-out run did not use the frozen training scale.')
        old = {h.header['MASKDEF_ID']: h.data for h in before if 'MASKDEF_ID' in h.header}
        new = {h.header['MASKDEF_ID']: h.data for h in after if 'MASKDEF_ID' in h.header}
        if set(old) != set(new) or len(old) != 811:
            raise ValueError('The held-out run did not preserve the 811 fitted fiber IDs.')
        for fid in old:
            a, b = old[fid], new[fid]
            for field in ('OPT_WAVE', 'OPT_MASK', 'BOX_WAVE', 'BOX_MASK', 'BOX_COUNTS'):
                np.testing.assert_array_equal(a[field], b[field], err_msg=f'fiber {fid}, {field}')
            original = a['OPT_COUNTS']
            if np.array_equal(original, b['OPT_COUNTS'], equal_nan=True):
                factor = 1.
            else:
                good = a['OPT_MASK'] & np.isfinite(original) & (abs(original) > 1.)
                factor = float(np.median(b['OPT_COUNTS'][good] / original[good]))
                np.testing.assert_allclose(b['OPT_COUNTS'], original * factor, rtol=1e-12, atol=1e-10)
            for field, exponent in (('OPT_COUNTS_IVAR', -2), ('OPT_COUNTS_NIVAR', -2),
                                    ('OPT_COUNTS_SIG', 1), ('OPT_COUNTS_SIG_DET', 1),
                                    ('OPT_COUNTS_SKY', 1)):
                np.testing.assert_allclose(b[field], a[field] * factor**exponent,
                                           rtol=1e-12, atol=1e-10, err_msg=f'fiber {fid}, {field}')
            factors[fid] = factor
    return factors


def score(wide, fit, factors, ob):
    reference = wide['observations'][str(ob)]['stars']
    if set(f for f, s in factors.items() if s != 1) != {r['fibre'] for r in reference}:
        raise ValueError('The native application and the independent isolation selection disagree.')
    records = []
    for star in reference:
        fid = star['fibre']
        values = star['ratios']
        records.append({
            'fiber': fid, 'core_electrons': star['core_e'], 'matched_rows': star['n_rows'],
            'application_factor': factors[fid],
            'native_optimal': values['pypeit_optimal'],
            'boxcar': values['pypeit_boxcar'],
            'joint_gaussian': values['joint'],
            'single_optimal_scale': values['pypeit_optimal'] * fit['wide_to_optimal'],
            'aperture_anchored_optimal': values['pypeit_optimal'] * factors[fid],
            'aperture_anchored_optimal_no_oh_cut': star['no_oh_cut_ratios']['pypeit_optimal'] * factors[fid],
            'aperture_anchored_optimal_no_blank_subtraction': (
                star['raw_ratios']['pypeit_optimal'] * factors[fid]
            )
        })
    diagnostics = {}
    for key in records[0].keys() - {'fiber', 'core_electrons', 'matched_rows', 'application_factor'}:
        residual = 100. * (np.array([r[key] for r in records]) - 1.)
        diagnostics[key] = {
            'p10_median_p90_percent': np.quantile(residual, [.1, .5, .9]).tolist(),
            'median_absolute_percent': float(np.median(abs(residual)))
        }
    return diagnostics, records


def plot(result, path):
    metrics = result['validation']
    samples = result['fibers']
    keys = ('native_optimal', 'single_optimal_scale', 'aperture_anchored_optimal', 'boxcar', 'joint_gaussian')
    labels = ('Native optimal', 'One scale for optimal', 'Boxcar-anchored optimal', 'Native boxcar', 'Joint Gaussian')
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), layout='constrained')
    lo, med, hi = np.array([metrics[k]['p10_median_p90_percent'] for k in keys]).T
    for i, name in enumerate(keys):
        color = '#126e82' if name == 'aperture_anchored_optimal' else '#555e6b'
        axes[0].errorbar(med[i], i, xerr=[[med[i]-lo[i]], [hi[i]-med[i]]],
                         fmt='o', capsize=3, color=color)
    axes[0].axvline(0., color='.5', linewidth=.8)
    axes[0].set(yticks=range(len(keys)), yticklabels=labels, xlabel='Difference from wide aperture (%)',
                title='Median and 10th–90th percentiles')
    axes[0].invert_yaxis()
    for name, label, color in zip((keys[0], keys[2]), (labels[0], labels[2]), ('#ad5530', '#126e82')):
        axes[1].scatter([r['core_electrons'] for r in samples], [100*(r[name]-1.) for r in samples],
                        label=label, color=color, s=22)
    axes[1].axhline(0., color='.5', linewidth=.8)
    axes[1].set(xscale='log', xlabel='Median signal in two-pixel core (e⁻)',
                ylabel='Difference from wide aperture (%)', title=f'{len(samples)} held-out targets')
    axes[1].legend(frameon=False, fontsize=9)
    figure.suptitle('4MOST LRS-B red · OB 5148408 · 844–886 nm')
    figure.savefig(path, dpi=175)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline', 'corrected', 'wide_reference', 'fit', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--held-out', default='5148408')
    args = parser.parse_args()
    fit = json.loads(args.fit.read_text())
    if args.held_out == fit['ob']:
        parser.error('The held-out exposure must differ from the training exposure.')
    factors = extract_factors(args.baseline, args.corrected, fit['wide_to_boxcar'])
    validation, fibers = score(json.loads(args.wide_reference.read_text()), fit, factors, args.held_out)
    result = {'training': fit, 'held_out_ob': args.held_out, 'n_fibers': len(fibers),
              'validation': validation, 'fibers': fibers}
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / 'pypeit_4most_aperture_heldout'
    destination.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    plot(result, destination.with_suffix('.png'))
    print(json.dumps(validation, indent=2))
