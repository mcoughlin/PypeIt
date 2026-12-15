#!/usr/bin/env zsh
# Calibrate and reduce one night of one LRS detector: reduce_night.zsh <CCDLRA|CCDLRB> <night dir> [channels]
# The night directory holds manifest.csv and raw/ (see night_manifest.py); spec1d files land in <night dir>/redux_<channel>/Science.
set -u
detector="$1"; night="${2:A}"; shift 2
channels=($@); (( $#channels )) || channels=(BLUE GREEN RED)
here="${0:A:h}"
if [[ $detector == CCDLRA ]]; then prefix=lrsa; science=(6 818); else prefix=lrsb; science=(5 816); fi
zsh "$here/calibrate_night.zsh" $detector "$night" $channels
failed=0
for channel in $channels; do
  lower=${channel:l}
  [[ -e "$night/wave_$lower.npy" ]] || { echo "$channel has no wavelength solution"; failed=1; continue; }
  zsh "$here/run_arm.zsh" vista_4most_${prefix}_${lower} "$night" "$night/redux_$lower" \
      "$night/extract_$lower.npz" "$night/wave_$lower.npy" $science || { echo "$channel reduction failed"; failed=1; continue; }
  echo "$channel $(ls "$night/redux_$lower/Science"/spec1d*.fits 2>/dev/null | wc -l | tr -d ' ') spec1d"
done
exit $failed
