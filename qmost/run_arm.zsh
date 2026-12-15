#!/usr/bin/env zsh
# Seed calibrations and reduce the science in one night's data directory for one LRS detector.
#   run_arm.zsh <spectrograph> <data dir> <redux dir> <extractions.npz> <wavelengths.npy> <first> <stop>
set -eu
spec="$1"; data="${2:A}"; redux="${3:A}"; extractions="${4:A}"; wavelengths="${5:A}"; first="$6"; stop="$7"
here="${0:A:h}"
# Python and the PypeIt scripts come from QMOST_BIN, else from the python on PATH.
venv="${QMOST_BIN:-$(dirname "$(command -v python)")}"
mkdir -p "$redux/raw"
"$venv/python" - "$data" "$redux/raw" <<'PY'
import csv, sys
from pathlib import Path
data, out = map(Path, sys.argv[1:])
for row in csv.DictReader(open(data / 'manifest.csv')):
    if row['role'] in ('science', 'bias', 'arc', 'day'):
        link = out / f"{row['dp_id']}.fits.fz"
        if not link.exists():
            link.symlink_to((data / 'raw' / link.name).resolve())
PY
export MPLCONFIGDIR="${MPLCONFIGDIR:-$redux/mplconfig}" OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=1
"$venv/python" "$here/seed_arm.py" "$spec" "$extractions" "$wavelengths" "$data" "$redux" --science "$first" "$stop" > "$redux/seed.log" 2>&1
variable=$("$venv/python" -c "from pypeit.spectrographs.util import load_spectrograph as l; print(l('$spec').trace_environment)")
export "$variable=$redux/qmost_trace.npz"
cd "$redux"
"$venv/pypeit_setup" -r "$redux/raw" -s "$spec" -d "$redux/setup" -c all -o > "$redux/setup.log" 2>&1
"$venv/python" - "$redux/setup/${spec}_A/${spec}_A.pypeit" "$redux/$spec.pypeit" <<'PY'
import sys
from pathlib import Path
source, target = map(Path, sys.argv[1:])
target.write_text(source.read_text().replace('setup read', '[scienceframe]\n    [[process]]\n        mask_cr = False\n\nsetup read', 1))
PY
"$venv/run_pypeit" "$redux/$spec.pypeit" -r "$redux" --ncpu 1 -o > "$redux/run.log" 2>&1
