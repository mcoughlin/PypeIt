# 4MOST LRS night calibration

PypeIt cannot yet trace the 4MOST LRS fibres or solve their wavelengths itself,
so these scripts do it outside PypeIt and hand the results to the
`vista_4most_lrs{a,b}_{blue,green,red}` adapters as native calibration files.

A night directory holds `manifest.csv` (role, dp_id, origfile, dp_type,
access_url) and the raw frames in `raw/<dp_id>.fits.fz`. `night_manifest.py`
builds one from listings of the ESO raw archive and downloads the frames: the
science exposures, the next morning's biases, ThAr and Fabry-Perot arcs and
dome flats, and the nearest twilight flats.

```bash
reduce_night.zsh CCDLRB /path/to/night            # all three channels
reduce_night.zsh CCDLRA /path/to/night BLUE GREEN
```

For each channel, `calibrate_night.zsh` extracts every frame (`extract_arm.py`)
and fits ThAr plus Fabry-Perot air wavelengths for every fibre (`wave_arm.py`).
`run_arm.zsh` then writes the PypeIt calibrations (`seed_arm.py`) and runs
`run_pypeit`. The spec1d files land in `<night>/redux_<channel>/Science`.

`xp_response.py` fits the relative spectral response of one exposure from the
Gaia XP spectra of the stars it observed; it needs network access to the Gaia
archive.

## Image

`Dockerfile` builds the runtime that the SkyPortal OSG service runs: this
branch's PypeIt, these scripts on `PATH`, and GaiaXPy. The `docker_4most`
workflow publishes it to `ghcr.io/<owner>/pypeit-4most` from the
`4most-lrs-full` branch.
