#!/usr/bin/env zsh
# Trace, extract and wavelength-calibrate every channel of one night: calibrate_night.zsh <CCDLRA|CCDLRB> <night dir> [channels]
set -u
detector="$1"; night="${2:A}"; shift 2
channels=($@); (( $#channels )) || channels=(BLUE GREEN RED)
here="${0:A:h}"
if [[ $detector == CCDLRA ]]; then science=(6 818); else science=(5 816); fi
for channel in $channels; do
  lower=${channel:l}
  [[ -e "$night/extract_$lower.npz" ]] || python3 "$here/extract_arm.py" $channel $detector "$night" "$night/extract_$lower.npz" > "$night/extract_$lower.log" 2>&1 || { echo "$channel extract failed"; continue; }
  python3 "$here/wave_arm.py" $channel "$night/extract_$lower.npz" "$night/wave_$lower.npy" --science $science > "$night/wave_$lower.log" 2>&1 || { echo "$channel wave failed"; continue; }
  python3 -c "
import json; q = json.load(open('$night/wave_$lower.json')); j = q['joint_etalon']
print('$channel', 'ThAr', j['fit_lines'], round(j['fit_rms_angstrom'], 3), 'etalon held-out', round(q['etalon_heldout_rms_angstrom'], 4), 'modes', q['etalon_modes_per_fibre_min_median_max'], 'air', [round(v) for v in q['air_min_max']])"
done
