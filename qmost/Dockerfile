# syntax=docker/dockerfile:1
#
# 4MOST LRS reduction runtime for the SkyPortal OSG service: PypeIt from this branch,
# the night-calibration scripts on PATH in /opt/qmost, and GaiaXPy for the Gaia XP
# flux response. Build from the root of a git clone (not a worktree): setuptools_scm
# finds PypeIt's package data through git.
#   docker build -f qmost/Dockerfile .
FROM python:3.12-slim-bookworm

# GaiaXPy 2.1.4 is the version the XP responses were validated with.
ARG GAIAXPY_VERSION=2.1.4

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    NUMBA_CACHE_DIR=/tmp/numba \
    XDG_CACHE_HOME=/opt/cache \
    PATH=/opt/qmost:$PATH

# The calibration drivers are zsh scripts.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git zsh ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install from the build context without copying it, and its .git, into the image.
RUN --mount=type=bind,source=.,target=/src,rw \
    python -m pip install --upgrade pip \
    && pip install /src numba requests "gaiaxpy==${GAIAXPY_VERSION}" \
    && cp -r /src/qmost /opt/qmost \
    && chmod +x /opt/qmost/*.zsh /opt/qmost/*.py

# Importing PypeIt looks up observatory sites, which astropy downloads unless they are
# cached. OSG workers have no network, so the site registry ships in the image.
RUN mkdir -p /opt/cache/astropy \
    && python -c "from astropy.coordinates import EarthLocation; EarthLocation.get_site_names()" \
    && chmod -R a+rX /opt/cache

# Fail the build unless, without internet, every adapter loads, the scripts import, and the
# extraction recovers a known fibre.
RUN cd /opt/qmost && python - <<'PY'
from astropy.utils.data import conf
conf.allow_internet = False
import numpy as np
from pypeit.spectrographs.util import load_spectrograph
import comb_model, extract_arm, night_manifest, qa_spec1d, seed_arm, wave_arm, xp_response  # noqa: F401
from gaiaxpy import calibrate  # noqa: F401
from qmost_extract import extract

for arm in 'ab':
    for channel in ('blue', 'green', 'red'):
        assert load_spectrograph(f'vista_4most_lrs{arm}_{channel}').channel == channel.upper()
for name in ('ThAr_XSHOOTER_UVB_lines.dat', 'ThAr_XSHOOTER_VIS_lines.dat'):
    assert (wave_arm.LISTS / name).is_file(), name
rows = np.arange(40.)[:, None]
trace = np.array([[15.0] * 4, [21.0] * 4])
sigma = np.full((2, 4), 1.3)
image = sum(a * np.exp(-0.5 * ((rows - t) / 1.3)**2) / (1.3 * np.sqrt(2 * np.pi))
            for a, t in ((100., 15.), (40., 21.)))
flux = extract(np.repeat(image, 4, axis=1)[:, :4], trace, sigma)
assert np.allclose(flux, [[100.] * 4, [40.] * 4], rtol=1e-3), flux
print('4MOST LRS runtime OK')
PY

WORKDIR /work
CMD ["zsh"]
