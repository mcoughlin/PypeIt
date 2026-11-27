# Held-out 4MOST aperture calibration

The training exposure is ESO OB 5148227. `training.json` records the
median of `wide_aperture / boxcar` across five isolated stars. The wide
reference uses a fractional-pixel, 4.75-pixel-radius sum and a residual
background estimated from nearby sky fibres. It uses the same PypeIt 2D
sky model for the wide sum, optimal, boxcar, and joint extractions.
Comparisons use common valid 844–886 nm samples after excluding strong
sky-line rows. `wide_reference.json` contains the growth curves, ratios,
and aperture selection for both exposures.

The formula on a science fibre is `OPT_new = OPT_native * scale`, where
`scale = 1.013349531169947 * median(BOX) / median(OPT)` and the two medians
use the same valid spec1d rows in 844–886 nm. The correction preserves
the optimal spectral shape. It is opt-in and selects only bright, isolated
science fibres. The shared uncertainty in the normalization is separate
from the conditionally rescaled per-sample uncertainties.

## Reproduce the held-out run

1. Use the code from draft PR #2257 and the commissioning seed bundle in
   the parent directory. Use the same calibration files as the opening
   exposure and replace its raw science frame with the single LRS-B red
   frame for OB 5148408. [ESO raw science frame](https://dataportal.eso.org/dataPortal/file/QMOST.2026-11-27T01:32:21.381)
2. Generate the held-out `.pypeit` file with `pypeit_setup`. Put the
   observatory files for OB 5148408 and the same calibration data in a
   single raw directory. As in the original reproduction, set
   `mask_cr = False` and export `PYPEIT_4MOST_TRACE` to the seeded trace.
3. Put the seeded `Calibrations` in each reduction directory (or seed each
   separately). Set `PYPEIT_FILE` to the absolute held-out `.pypeit` path.
   Run the baseline and opt-in variants in separate reduction directories.

   ```sh
   unset PYPEIT_4MOST_APERTURE_SCALE
   run_pypeit "$PYPEIT_FILE" -r "$BASELINE_DIR" --ncpu 1 -o
   export PYPEIT_4MOST_APERTURE_SCALE=1.013349531169947
   run_pypeit "$PYPEIT_FILE" -r "$CORRECTED_DIR" --ncpu 1 -o
   ```

4. Set `BEFORE` and `AFTER` to the baseline and corrected `spec1d` FITS
   paths and `REPORT_DIR` to the desired report directory. From this
   directory, score the frozen run against the archived wide-aperture sums.

   ```sh
   python validate_aperture_calibration.py "$BEFORE" "$AFTER" \
     wide_reference.json training.json "$REPORT_DIR"
   ```
