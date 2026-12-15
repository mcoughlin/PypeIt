"""Write native PypeIt calibration products for one 4MOST LRS detector from its trace and wavelength fits."""
import argparse
import csv
import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.io import fits
from numpy.polynomial.legendre import legvander2d

from pypeit import flatfield, slittrace, utils, wavecalib, wavetilts
from pypeit.core import wave as pypeit_wave
from pypeit.core.fitting import PypeItFit
from pypeit.core.wavecal.wv_fitting import WaveFit
from pypeit.images import buildimage
from pypeit.spectrographs.util import load_spectrograph

NSPEC, NSPAT = 6144, 6160
# Spectral order of the 2D wavelength map: blue needs more terms (see wave_arm.PIXEL_DEGREE).
# Slit positions with no fibre trace on any detector of that spectrograph.
INACTIVE = {2: [], 3: [732]}
SPEC_ORDER = {'BLUE': 10, 'GREEN': 7, 'RED': 6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spectrograph')
    parser.add_argument('extractions', type=Path)
    parser.add_argument('wavelengths', type=Path, help='Air wavelengths, science traces x detector columns.')
    parser.add_argument('data', type=Path, help='Directory with manifest.csv and raw/.')
    parser.add_argument('reduction', type=Path)
    parser.add_argument('--science', type=int, nargs=2, default=(5, 816))
    args = parser.parse_args()
    spec = load_spectrograph(args.spectrograph)
    redux = args.reduction.absolute()
    calib = redux / 'Calibrations'
    calib.mkdir(parents=True, exist_ok=True)
    with (args.data / 'manifest.csv').open() as stream:
        manifest = list(csv.DictReader(stream))
    raw = {}
    for row in manifest[::-1]:
        raw[row['role']] = args.data / 'raw' / f"{row['dp_id']}.fits.fz"  # first of each role

    with fits.open(raw['science']) as hdu:
        table = hdu['FIBINFO'].data
    table = table[table['FIB_ROOT'] == spec.fiber_root]
    table = table[np.argsort(table['SLIT_POS'])]
    lo, hi = args.science
    flip = (slice(None), slice(None, None, -1)) if spec.spectral_flip else (slice(None), slice(None))
    with np.load(args.extractions) as source:
        trace = source['trace'][lo:hi][flip].T.copy()
        twilight = np.stack([t[lo:hi][flip] for t in source['twilight']])
    air = np.load(args.wavelengths).astype(float)[flip].T
    # Extend fibres whose comb ends early (faint ones) from their neighbours, so they do not clip every
    # fibre's range: neighbour mean plus the offset over the 300 nearest rows the fibre does cover.
    common = np.mean(np.isfinite(air), axis=1) >= 0.9
    complete = np.flatnonzero(np.all(np.isfinite(air[common]), axis=0))
    for j in np.flatnonzero(np.any(common[:, None] & ~np.isfinite(air), axis=0)):
        below, above = complete[complete < j], complete[complete > j]
        reference = np.mean(air[:, list(below[-1:]) + list(above[:1])], axis=1)
        have = np.flatnonzero(np.isfinite(air[:, j]) & np.isfinite(reference))
        need = np.flatnonzero(common & ~np.isfinite(air[:, j]))
        near = have[np.argsort(np.min(np.abs(have[:, None] - need[None, :]), axis=1))[:300]]
        air[need, j] = reference[need] + np.median(air[near, j] - reference[near])
    air[~common] = np.nan
    table = table[~np.isin(table['SLIT_POS'], INACTIVE[spec.fiber_root])]
    if trace.shape[1] != len(table):
        raise ValueError(f'{trace.shape[1]} traces but {len(table)} fibre positions')
    slit_position = table['SLIT_POS'].astype(int)
    fibre_ids = table['FIB_ID'].astype(int)
    fibre_types = np.where(table['FIB_USE'] == 3, 'SKY', np.where(table['FIB_USE'] == 2, 'UNUSED', 'SCI'))

    # The native Fiber path applies one scalar throughput per fibre.
    st = np.nanmedian(twilight[:, :, 1500:4600], axis=2)
    st /= np.nanmedian(st, axis=1)[:, None]
    throughput = np.nanmedian(st, axis=0)
    dead = ~(np.isfinite(throughput) & (throughput > 0.02))
    throughput[dead] = 1.0
    vac = pypeit_wave.airtovac(air * u.AA).value
    valid_rows = np.all(np.isfinite(air), axis=1)
    groups = np.split(np.arange(trace.shape[1]), np.flatnonzero(np.diff(trace[NSPEC // 2]) > 14) + 1)
    left = np.column_stack([trace[:, g[0]] - 5 for g in groups])
    right = np.column_stack([trace[:, g[-1]] + 5 for g in groups])
    if np.any(left[:, 1:] <= right[:, :-1]):
        raise ValueError('Fibre block boundaries overlap.')
    block = np.empty(len(slit_position), dtype=int)
    for k, g in enumerate(groups):
        block[g] = k
    np.savez_compressed(redux / 'qmost_trace.npz', trace=trace, left=left, right=right, block=block,
                        slit_position=slit_position, valid_rows=valid_rows)

    def store(product):
        product.set_paths(calib, 'A', ['0'], 'DET01')
        product.to_file(overwrite=True)
        print(product.get_path(), flush=True)
        return product.get_path()

    slits = slittrace.SlitTraceSet(left_init=left, right_init=right, pypeline='Fiber', nspec=NSPEC,
                                   nspat=NSPAT, PYP_SPEC=spec.name, detname='DET01')
    slitpath = store(slits)
    order = (SPEC_ORDER[spec.channel], 3)
    low = float(np.floor(np.nanmin(vac) / 100) * 100)
    span = float(np.ceil(np.nanmax(vac) / 100) * 100) - low
    disp = float(np.nanmedian(np.abs(np.diff(vac, axis=0))))
    coefs = np.zeros((order[0] + 1, order[1] + 1, len(groups)))
    fits_1d, qa = [], []
    for j, g in enumerate(groups):
        x = np.broadcast_to(np.linspace(-1, 1, NSPEC)[:, None], (NSPEC, len(g)))
        y = 2 * trace[:, g] / (NSPAT - 1) - 1
        target = (vac[:, g] - low) / span
        train = np.isfinite(target) & (np.arange(NSPEC)[:, None] % 16 == 0)
        test = np.isfinite(target) & (np.arange(NSPEC)[:, None] % 16 == 8)
        value = np.linalg.lstsq(legvander2d(x[train], y[train], order), target[train], rcond=None)[0]
        coefs[:, :, j] = value.reshape(order[0] + 1, order[1] + 1)
        res = span * (legvander2d(x[test], y[test], order) @ value - target[test])
        rms = float(np.sqrt(np.mean(res**2)))
        qa.append({'spat_id': int(slits.spat_id[j]), 'fit_rms_A': rms,
                   'held_out_abs95_A': float(np.quantile(abs(res), .95))})
        fits_1d.append(WaveFit(int(slits.spat_id[j]),
                               pypeitfit=PypeItFit(fitc=np.array([low, span]), func='polynomial'),
                               cen_wave=low + span / 2, cen_disp=disp, rms=rms / disp, fwhm=2.8,
                               wave_soln=vac[:, g[len(g) // 2]].copy()))
    nt = len(groups)
    pars = spec.default_pypeit_par()
    store(wavetilts.WaveTilts(coefs, nt, slits.spat_id, np.full(nt, order[1]), np.full(nt, order[0]),
                              'legendre2d', bpmtilts=np.zeros(nt, dtype=int), PYP_SPEC=spec.name,
                              slits_filename=slitpath.name, spat_flexure=0.0))
    store(wavecalib.WaveCalib(
        wv_fits=np.asarray(fits_1d, dtype=object), nslits=nt,
        fwhm_map=np.array([PypeItFit(fitc=np.array([[2.8]]), func='polynomial2d') for _ in groups],
                          dtype=object),
        spat_ids=slits.spat_id, PYP_SPEC=spec.name, lamps='ThAr + FPE',
        strpar=json.dumps(utils.jsonify(pars['calibrations']['wavelengths'].data))))
    store(flatfield.FiberFlatImages(fiber_ids=fibre_ids, fiber_types=fibre_types,
                                    fiber_throughput=throughput, PYP_SPEC=spec.name))
    (redux / 'import_qa.json').write_text(json.dumps(
        {'blocks': qa, 'dead_fibres': fibre_ids[dead].tolist(), 'wave_low_span_A': [low, span],
         'valid_rows': int(valid_rows.sum())}, indent=2))

    par = pars['calibrations']['traceframe']
    par['process']['use_biasimage'] = False
    par['process']['mask_cr'] = False
    image = buildimage.buildimage_fromlist(spec, 1, par, [str(raw['day'])])
    flat = flatfield.FlatImages(pixelflat_raw=image.image.astype(np.float32), spat_id=slits.spat_id,
                                PYP_SPEC=spec.name)
    flat.set_paths(calib, 'A', ['0'], 'DET01')
    flat.to_file(overwrite=True)
    print('block fit rms median/max', np.median([q['fit_rms_A'] for q in qa]),
          max(q['fit_rms_A'] for q in qa), 'dead', fibre_ids[dead].tolist())


if __name__ == '__main__':
    main()
