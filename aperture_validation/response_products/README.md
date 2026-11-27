# Relative BOSS response products for PypeIt LRS-B red

The response is a smooth multiplicative spline fitted with equal
exposure weights. In each of four validation folds, one complete exposure
was held out. The fit and validation used common BOSS/PypeIt samples,
the existing sky and telluric masks, and 844–886 nm normalization.
The median absolute 924–930 nm residual fell from 41.2% to 2.3% over
33 matches. This evaluates transfer between exposures because the training
exposures include 924–930 nm. `response_fit.json` contains all four fold
curves and the final fit to all 33 matches. The product writer uses that
final fit. `response_support.json` records training-star counts by bin.

## Inputs and command

Use the native LRS-B red `spec1d` from the commissioning runs in this
reproduction branch and the corresponding `telluric_<OB>.fits.gz` here.
The script also accepts the original standalone telluric FITS with
`WAVE_AIR`, `RED_TRANS`, `RED_TEL`, and `FIBINFO`. The compact inputs
preserve the original transmission, wavelengths, and validity mask across
all assigned fibres. The four input exposures are listed below.

| ESO OB | Raw science exposure |
| --- | --- |
| 5148227 | [QMOST.2026-11-27T00:47:46.453](https://dataportal.eso.org/dataPortal/file/QMOST.2026-11-27T00:47:46.453) |
| 5148408 | [QMOST.2026-11-27T01:32:21.381](https://dataportal.eso.org/dataPortal/file/QMOST.2026-11-27T01:32:21.381) |
| 5148414 | [QMOST.2026-11-27T02:04:33.954](https://dataportal.eso.org/dataPortal/file/QMOST.2026-11-27T02:04:33.954) |
| 5148476 | [QMOST.2026-11-27T07:21:08.711](https://dataportal.eso.org/dataPortal/file/QMOST.2026-11-27T07:21:08.711) |

The delivered products use the native opening spectrum and aperture-mode
`spec1d` files with `APERSCL=1.013349531169947` for the other three. Set
`SPEC1D` to the native FITS path for the observation being processed.
Repeat the `--dataset` argument to process more than one exposure.

```sh
python apply_boss_response.py --response response_fit.json \
  --support response_support.json --qa products_qa.json \
  --dataset 5148414 "$SPEC1D" telluric_5148414.fits.gz response_5148414.fits
```

## FITS layout

Each compact product has 812 rows in `FIBINFO` order, including one
inactive slot, with 6144 native optimal-extraction samples per row.
`WAVE_VAC` is in Angstrom and `OPT_MASK` is the original PypeIt mask.
`TEL_ORIG_WAVE` (air Angstrom), `TEL_ORIG_TRANS`, and `TEL_ORIG_MASK`
preserve the original telluric grid. `TEL_TRANS` and `TEL_MASK` report
its projection to the native optimal grid. Mask images use 1 for valid.
For the stricter validation mask, also require `TEL_TRANS >= 0.90` in the
red window.

`RESP_FACTOR` is the instrumental multiplier. `RESP_CORR` contains the
original optimal counts times that multiplier. It additionally divides
by atmospheric transmission in the red fitted window. `RESP_IVAR`
propagates the native inverse variance by the squared total multiplier.
These are relative electron counts with uncertainties conditional on the
calibration. The products use a compact FITS layout and the original
PypeIt `spec1d` files remain the native extraction products.

`RESP_FLAGS` is a bit mask. Corrected values are finite only where the
flags are zero. Flagged inverse variances are zero. The supported windows
are 844 ≤ λ < 886 nm and 895 ≤ λ ≤ 930 nm in vacuum.

| Value | Flag | Meaning |
| ---: | --- | --- |
| 1 | `OUTSIDE` | Outside the fitted windows |
| 2 | `INPUTBAD` | Native mask or invalid wavelength, counts, or inverse variance |
| 4 | `TELMASK` | Original telluric mask or unavailable bracketing samples |
| 8 | `LOWTRANS` | Red transmission below 0.85 |
| 16 | `NOFIT` | No training star constrains the one-nanometre bin |
| 32 | `INACTIVE` | Fibre has no native spectrum |

The writer verifies every FITS checksum and the saved wavelengths, masks,
correction arrays, and fibre IDs before publishing each output file.
