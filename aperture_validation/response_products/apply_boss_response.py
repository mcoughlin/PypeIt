"""Write and verify compact relative-response FITS products from PypeIt spec1d."""

import argparse
import hashlib
import json
from pathlib import Path

from astropy.io import fits
from astropy.table import Table
import astropy.units as u
import numpy as np
from scipy.interpolate import BSpline

from pypeit.core.wave import airtovac


TEL_FLOOR = .85
FLAGS = (
    ('OUTSIDE', 'Outside the fitted vacuum wavelength windows'),
    ('INPUTBAD', 'Native PypeIt mask, invalid wavelength, counts or inverse variance'),
    ('TELMASK', 'Original red telluric mask or no valid bracketing samples'),
    ('LOWTRANS', 'Red transmission below 0.85'),
    ('NOFIT', 'No training BOSS star constrains the fitted one-nanometre bin'),
    ('INACTIVE', 'No native PypeIt spectrum for this assigned fibre')
)
FIBRE_FIELDS = ('FIB_ID', 'SLIT_POS', 'FIB_USE', 'FIB_ST', 'OBJ_UID', 'OBJ_RA', 'OBJ_DEC')


def in_windows(wave, windows):
    inside = np.zeros(wave.shape, dtype=bool)
    for lo, hi in windows:
        inside |= (wave >= lo) & (wave < hi)
    return inside | (wave == windows[-1][-1])


def project_telluric(wave_nm, air, trans, mask):
    """Project transmission without interpolating across a masked source sample."""
    available = np.isfinite(air) & (air > 0.)
    vac = airtovac(air[available].astype(float) * u.AA).value / 10.
    projected = np.full_like(wave_nm, np.nan)
    if len(vac) < 2 or np.any(np.diff(vac) <= 0):
        if len(vac) > 1:
            raise ValueError('The original telluric wavelength grid is not monotonic.')
        return projected
    values, good = trans[available], mask[available]
    source_rows = np.flatnonzero(available)
    targets = np.flatnonzero(np.isfinite(wave_nm) & (wave_nm >= vac[0]) & (wave_nm <= vac[-1]))
    x = wave_nm[targets]
    right = np.searchsorted(vac, x)
    left = np.maximum(right - 1, 0)
    exact = x == vac[right]
    adjacent = source_rows[right] == source_rows[left] + 1
    use = good[right] & (exact | (good[left] & adjacent))
    pos, x = targets[use], x[use]
    projected[pos] = np.interp(x, vac, values)
    return projected


def response_model(report):
    breaks = np.asarray(report['spline_breaks_nm'])
    degree = report['spline_degree']
    knots = np.r_[np.repeat(breaks[0], degree), breaks, np.repeat(breaks[-1], degree)]
    model = report['all_exposure_fit_not_used_for_validation']
    coefficients = np.r_[0., model['coefficients']]
    spline = BSpline(knots, coefficients, degree, extrapolate=False)
    lower, upper = report['normalization_nm']
    anchor = np.mean(spline(np.arange(lower + .5, upper, 1.)))

    def evaluate(wavelength):
        return np.exp(spline(wavelength) - anchor)

    grid = np.asarray(report['correction_curve_grid_nm'])
    used = in_windows(grid, report['training_windows_nm'])
    archive = np.asarray(model['correction_curve'], dtype=float)
    np.testing.assert_allclose(evaluate(grid[used]), archive[used], rtol=1e-12)
    return evaluate


def metadata(report_path, report, ob, source):
    hdr = fits.Header()
    hdr['OBID'] = int(ob)
    hdr['PYP_SPEC'] = 'vista_4most_lrsb_red'
    hdr['RSPPROD'] = ('LRSB_RELRESP', 'Relative optimal-extraction response product')
    hdr['RSPVER'] = 1
    hdr['SRCFILE'] = source.name
    hdr['RSPSHA'] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    hdr['RSPSRC'] = 'BOSS 4-OB fit'
    hdr['NREF'] = sum(report['matched_sample_counts'].values())
    hdr['NREFEXP'] = len(report['matched_sample_counts'])
    hdr['TELFLOOR'] = TEL_FLOOR
    hdr['ANCHLO'], hdr['ANCHHI'] = report['normalization_nm']
    for i, (lo, hi) in enumerate(report['training_windows_nm'], 1):
        hdr[f'RWIN{i}LO'], hdr[f'RWIN{i}HI'] = lo, hi
    hdr.add_history('Inputs are native PypeIt OPT counts and inverse variance, in relative electrons.')
    hdr.add_history('RESP_CORR applies the instrumental response and divides by red transmission.')
    hdr.add_history('The anchor band uses native counts without telluric division.')
    hdr.add_history('RESP_IVAR propagates input variance, conditional on both calibration models.')
    hdr.add_history('No physical flux calibration or instrumental response extrapolation is applied.')
    return hdr


def write_product(ob, source, pilot, target, report_path, report, support):
    evaluate = response_model(report)
    windows = report['training_windows_nm']
    bin_support = dict(zip(np.floor(support['bin_centers_nm']).astype(int), support['n_fit_stars']))
    with fits.open(source) as native, fits.open(pilot) as atmosphere:
        if native[0].header['PYP_SPEC'] != 'vista_4most_lrsb_red':
            raise ValueError(f'{ob}: unexpected PypeIt spectrograph.')
        if (native[0].header['DATE-OBS'] != atmosphere[0].header['DATE-OBS']
                or int(atmosphere[0].header.get('OBID', ob)) != int(ob)):
            raise ValueError(f'{ob}: native and telluric exposures do not match.')
        spectra = {e.header['MASKDEF_ID']: e.data for e in native if 'MASKDEF_ID' in e.header}
        fibre = atmosphere['FIBINFO'].data
        identifiers = fibre['FIB_ID']
        missing = set(identifiers) - set(spectra)
        if set(spectra) - set(identifiers) or len(fibre) != 812 or len(spectra) != 811 or missing != {1052}:
            raise ValueError(f'{ob}: fibre mapping disagrees with the previous commissioning runs.')
        wave_air = atmosphere['WAVE_AIR'].data.copy()
        original = atmosphere['RED_TRANS'].data.copy()
        reference_mask = (atmosphere['TEL_ORIG_MASK'].data != 0 if 'TEL_ORIG_MASK' in atmosphere
                          else np.isfinite(atmosphere['RED_TEL'].data))
        original_mask = np.isfinite(original) & (original > 0.) & reference_mask
        fibre_table = Table(fibre)[list(FIBRE_FIELDS)]
        fibre_table['NATIVE_ROW'] = np.array([f in spectra for f in identifiers], dtype=np.uint8)
        shape = wave_air.shape
        waves = np.full(shape, np.nan)
        corrected = np.full(shape, np.nan)
        factor = np.full(shape, np.nan, dtype=np.float32)
        corrected_ivar = np.zeros(shape, dtype=np.float64)
        native_mask = np.zeros(shape, dtype=np.uint8)
        transmission = np.full(shape, np.nan, dtype=np.float32)
        projected_mask = np.zeros(shape, dtype=np.uint8)
        flags = np.zeros(shape, dtype=np.uint8)
        common_good = np.zeros(shape, dtype=bool)
        header = metadata(report_path, report, ob, source)
        for key in ('FILENAME', 'DATE-OBS', 'MJD', 'EXPTIME', 'PYPELINE', 'VERSPYP', 'APERSCL'):
            if key in native[0].header:
                header[key] = native[0].header[key]
        for i, fid in enumerate(identifiers):
            if fid not in spectra:
                flags[i] = (1 << 5) | (1 << 1)
                continue
            spectrum = spectra[fid]
            waves[i] = spectrum['OPT_WAVE']
            if len(waves[i]) != shape[1]:
                raise ValueError(f'{ob}: unexpected PypeIt row count for fiber {fid}.')
            nm = waves[i] / 10.
            valid_wave = np.isfinite(nm) & (nm > 0.)
            fit_window = in_windows(nm, windows)
            red = (nm >= windows[-1][0]) & (nm <= windows[-1][1])
            native_mask[i] = spectrum['OPT_MASK']
            flux, ivar = spectrum['OPT_COUNTS'], spectrum['OPT_COUNTS_IVAR']
            t = project_telluric(nm, wave_air[i], original[i], original_mask[i])
            valid_t = np.isfinite(t) & (t > 0.)
            transmission[i] = t
            projected_mask[i] = valid_t
            support_at = np.zeros(len(nm), dtype=bool)
            support_index = np.floor(nm[fit_window]).astype(int)
            support_index = np.minimum(support_index, int(windows[-1][-1]) - 1)
            support_at[fit_window] = [bin_support.get(k, 0) > 0 for k in support_index]
            tests = (valid_wave & ~fit_window,
                     ~valid_wave | ~spectrum['OPT_MASK'] | ~np.isfinite(flux) | ~np.isfinite(ivar) | (ivar <= 0.),
                     red & ~valid_t, red & valid_t & (t < TEL_FLOOR), fit_window & ~support_at)
            for bit, bad in enumerate(tests):
                flags[i, bad] |= 1 << bit
            accepted = flags[i] == 0
            common_good[i] = accepted
            instrumental = evaluate(nm[accepted])
            total = instrumental / np.where(red[accepted], t[accepted], 1.)
            corrected[i, accepted] = flux[accepted] * total
            corrected_ivar[i, accepted] = ivar[accepted] / total**2
            factor[i, accepted] = instrumental

        fit_grid = np.asarray(report['correction_curve_grid_nm'])
        fit_response = report['all_exposure_fit_not_used_for_validation']['correction_curve']
        support_grid = [bin_support.get(min(int(w), int(windows[-1][-1]) - 1), 0) for w in fit_grid]
        curve = Table({'WAVE_VAC_NM': fit_grid, 'MULTIPLIER': np.asarray(fit_response, dtype=float),
                       'N_FIT_STARS': np.asarray(support_grid, dtype=np.int16)})
        curve['WAVE_VAC_NM'].unit = u.nm
        curve_hdu = fits.BinTableHDU(curve, name='RESPONSE')
        flag_header = fits.Header()
        for bit, (label, description) in enumerate(FLAGS):
            flag_header[f'BIT{bit}'] = (label, f'Value {1 << bit}')
            flag_header.add_history(description)
        flag_header.add_history('Zero means the sample was corrected.')

        def image(data, name, unit=None):
            hdr = None if unit is None else fits.Header({'BUNIT': unit})
            return fits.ImageHDU(data, name=name, header=hdr)

        output = fits.HDUList([
            fits.PrimaryHDU(header=header), fits.BinTableHDU(fibre_table, name='FIBINFO'),
            image(waves, 'WAVE_VAC', 'Angstrom'), image(native_mask, 'OPT_MASK'),
            image(corrected, 'RESP_CORR', 'electron'), image(corrected_ivar, 'RESP_IVAR', 'electron-2'),
            image(factor, 'RESP_FACTOR', '1'), fits.ImageHDU(flags, name='RESP_FLAGS', header=flag_header),
            image(transmission, 'TEL_TRANS', '1'), image(projected_mask, 'TEL_MASK'),
            image(wave_air, 'TEL_ORIG_WAVE', 'Angstrom'), image(original, 'TEL_ORIG_TRANS', '1'),
            image(original_mask.astype(np.uint8), 'TEL_ORIG_MASK'), curve_hdu
        ])
        output['OPT_MASK'].header['GOODVAL'] = (1, 'Native PypeIt good pixel')
        output['TEL_MASK'].header['GOODVAL'] = (1, 'Valid projected telluric transmission')
        output['TEL_ORIG_MASK'].header['GOODVAL'] = (1, 'Valid original red telluric sample')
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = target.with_suffix('.fits.part')
        try:
            output.writeto(stage, overwrite=True, checksum=True)
            with fits.open(stage, checksum=True) as check:
                check.verify('exception')
                if not all(h.verify_checksum() == 1 and h.verify_datasum() == 1 for h in check):
                    raise ValueError(f'{ob}: response product checksum failure.')
                for name, expected in (('WAVE_VAC', waves), ('OPT_MASK', native_mask),
                                       ('TEL_ORIG_WAVE', wave_air), ('TEL_ORIG_TRANS', original),
                                       ('TEL_ORIG_MASK', original_mask), ('TEL_TRANS', transmission),
                                       ('TEL_MASK', projected_mask), ('RESP_FLAGS', flags),
                                       ('RESP_CORR', corrected), ('RESP_IVAR', corrected_ivar),
                                       ('RESP_FACTOR', factor)):
                    np.testing.assert_array_equal(check[name].data, expected, err_msg=name)
                np.testing.assert_array_equal(check['FIBINFO'].data['FIB_ID'], identifiers)
                np.testing.assert_array_equal(np.isfinite(check['RESP_CORR'].data), common_good)
                np.testing.assert_array_equal(check['RESP_IVAR'].data > 0., common_good)
                np.testing.assert_array_equal(np.isfinite(check['RESP_FACTOR'].data), common_good)
                outside = np.isfinite(waves) & (waves > 0) & ~in_windows(waves / 10., windows)
                np.testing.assert_array_equal((check['RESP_FLAGS'].data & 1) != 0, outside)
                if np.sum(common_good.any(axis=1)) != 811:
                    raise ValueError(f'{ob}: at least one active fiber has no usable response samples.')
            stage.replace(target)
        finally:
            stage.unlink(missing_ok=True)
    red_edge = (waves >= 9240.) & (waves <= 9300.)
    return {'ob': str(ob), 'source': source.name, 'file': target.name, 'assigned_fibres': len(fibre),
            'native_fibres': len(spectra), 'inactive_fibre': 1052, 'samples_corrected': int(common_good.sum()),
            'red_edge_samples_corrected': int((common_good & red_edge).sum()),
            'samples_per_flag': {name: int(np.count_nonzero(flags & (1 << i)))
                                 for i, (name, _) in enumerate(FLAGS)}, 'bytes': target.stat().st_size}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--response', type=Path, required=True)
    parser.add_argument('--support', type=Path, required=True)
    parser.add_argument('--qa', type=Path, required=True)
    parser.add_argument('--dataset', nargs=4, metavar=('OB', 'SPEC1D', 'TELLURIC_FITS', 'OUTPUT_FITS'),
                        action='append', required=True)
    args = parser.parse_args()
    report = json.loads(args.response.read_text())
    support = json.loads(args.support.read_text())
    if (support['window_nm'] != report['training_windows_nm']
            or support['n_reference_spectra'] != sum(report['matched_sample_counts'].values())):
        raise ValueError('The support table does not match the response fit.')
    stats = []
    for ob, *paths in args.dataset:
        record = write_product(ob, *(Path(p) for p in paths), args.response, report, support)
        print(json.dumps(record), flush=True)
        stats.append(record)
    args.qa.write_text(json.dumps({'products': stats}, indent=2))
