# BOSS transport check at 924–930 nm

Use the same commissioning calibration seeds and the opt-in scale
`PYPEIT_4MOST_APERTURE_SCALE=1.013349531169947`. Replace the raw science
exposure in the setup with each public LRS-B red frame, one at a time.
Run `run_pypeit` with the calibration set and a separate reduction
directory for each exposure.

- [ESO OB 5148414](https://dataportal.eso.org/dataPortal/file/QMOST.2026-11-27T02:04:33.954)
- [ESO OB 5148476](https://dataportal.eso.org/dataPortal/file/QMOST.2026-11-27T07:21:08.711)

The native CLI logs the full applied grey factor per selected fibre.
The comparison recovers the unscaled spectrum by dividing the corrected
counts by this factor. It uses the BOSS coadds listed in the results,
matches the resolution, and compares on common samples after bringing
BOSS to the observed frame. Common masks reject unreliable BOSS pixels,
strong sky residuals, spikes, and low-transmission regions. Both spectra
use the same telluric transmission curve. The primary transmission
floor is 0.85, with 0.90 as a sensitivity check. Each spectrum is
normalized separately over the common 844–886 nm samples.

The grey correction multiplies both the normalization and test bands by
the same factor, so the normalized 924–930 nm residual should agree to
floating-point precision. This test checks the actual output spectra and
the comparison masks. It leaves wavelength-dependent response calibration
as a separate task.

## Reproduce the comparison

The `boss_transfer` directory contains the compact telluric products,
precise scale factors, reference manifests, per-fibre results, and plot.
For fibre 500 in OB 5148476, the listed daily coadd was chosen for better
unmasked BOSS coverage on both sides of 927 nm. The choice used wavelength
coverage before calculating residuals.

From `boss_transfer`, download the reference FITS files to their listed
paths under `boss/`. Each `matches_*.json` provides a `file` path and a
public `sas_url` for each reference. Set `SPEC_A` and `SPEC_B` to the two
native corrected `spec1d` FITS files.

```sh
python compare_aperture_boss.py \
  --dataset "$SPEC_A" factors_5148414.txt atmosphere_5148414.fits.gz matches_5148414.json \
  --dataset "$SPEC_B" factors_5148476.txt atmosphere_5148476.fits.gz matches_5148476.json \
  --variability variability.json --output boss_check
```
