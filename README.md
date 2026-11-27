# 4MOST LRS-B red draft PR reproduction

These files cover the public ESO commissioning exposure
`QMOST.2026-11-27T00:47:46.453`, OB 5148227. Use the code in the draft PR
branch `4most-lrsb-red`.

1. Unpack `reproduction.zip`. Install the draft PypeIt checkout with
   `python -m pip install -e /path/to/PypeIt` inside a clean environment.
2. Copy `manifest.csv` into a data directory. Download its `access_url`
   files into the `raw` subdirectory as `<dp_id>.fits.fz`. Set `BUNDLE`,
   `DATA`, and `REDUX` to absolute paths for the unpacked bundle, data,
   and reduction directories.
3. Import the published commissioning calibration seeds and run setup.

   ```sh
   python "$BUNDLE/seed_calibrations.py" "$DATA" "$REDUX" \
     --precomputed "$BUNDLE/portable_seed"
   export PYPEIT_4MOST_TRACE="$REDUX/qmost_trace.npz"
   pypeit_setup -r "$DATA/raw" -s vista_4most_lrsb_red -d "$REDUX/setup" -c all -o
   ```

4. Copy the `[scienceframe]` block from the bundled `commissioning.pypeit`
   into the generated `.pypeit` file. It disables cosmic-ray rejection for
   the commissioning comparison. Run the reduction.

   ```sh
   run_pypeit \
     "$REDUX/setup/vista_4most_lrsb_red_A/vista_4most_lrsb_red_A.pypeit" \
     -r "$REDUX" --ncpu 1 -o
   ```

5. Set `SPEC1D` to the generated spec1d FITS path and `ASSETS` to the
   directory containing the two comparison reference files. Regenerate
   the plot and numerical comparison.

   ```sh
   python "$BUNDLE/compare_extractions.py" "$SPEC1D" \
     "$ASSETS/joint_comparison_reference.fits.gz" "$REDUX/comparison" \
     --same-sky-joint "$ASSETS/common_sky_joint.npz"
   ```

`joint_comparison_reference.fits.gz` contains the wavelength, sky, and
sky-subtracted arrays and fiber IDs from the standalone joint reduction.
`common_sky_joint.npz` contains the standalone joint solve on the PypeIt
detector image minus the PypeIt sky model, using PypeIt's twilight
throughput scalar. Both joint products are reference inputs to the
comparison. The PypeIt run itself uses the public raw science pixels.
