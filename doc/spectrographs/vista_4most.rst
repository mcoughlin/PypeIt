VISTA/4MOST low-resolution spectrographs
========================================

Each low-resolution spectrograph (LRS-A and LRS-B) writes its blue, green
and red detectors as the ``BLUE_DATA``, ``GREEN_DATA`` and ``RED_DATA``
extensions of one raw file. There is one experimental adapter per
detector, ``vista_4most_lrs{a,b}_{blue,green,red}``. All six share the
``Fiber`` pipeline, select their spectrograph's ``FIB_ROOT`` from
``FIBINFO``, and read the trace calibration NPZ named by their own
environment variable, for example ``PYPEIT_4MOST_LRSB_GREEN_TRACE``.
The dispersion runs in opposite directions on the two spectrographs, so
``specflip`` is set per detector.

Blue and green adapters
-----------------------

The blue and green adapters follow the red ones. Their seed
calibrations come from the same day's lamp flat (traces), ThAr and
Fabry–Pérot exposures (wavelengths), and twilight flats (scalar fibre
throughput). The blue detector needs a higher-order pixel-to-wavelength
map than red or green: ThAr lines alone fit with 0.096 Angstrom rms at
degree 4 and 0.075 Angstrom at degree 6.

LRS-A commissioning adapter
---------------------------

The experimental ``vista_4most_lrsa_red`` adapter uses the same
``Fiber`` pipeline for the first low-resolution spectrograph. It reads
``CCDLRA`` exposures, selects ``FIB_ROOT=2`` from ``FIBINFO``, and uses
the detector's native dispersion direction. Set
``PYPEIT_4MOST_LRSA_TRACE`` to the LRS-A commissioning trace NPZ and seed
the reduction with LRS-A trace, ThAr/Fabry–Pérot wavelength, and twilight
calibrations. The BOSS response is fitted independently for this arm.

LRS-B commissioning adapter
---------------------------

The experimental ``vista_4most_lrsb_red`` adapter reduces unbinned red
exposures from the second 4MOST low-resolution spectrograph (LRS-B).
It uses PypeIt's ``Fiber`` pipeline and reads the science and sky fiber
assignments from the exposure's ``FIBINFO`` extension.

Run the commissioning example
-----------------------------

The `Development Suite fixture`_ provides a reduction for the public ESO
observing block (OB) 5148227. Install PypeIt with the adapter and use the
Development Suite checkout containing the fixture. From the root of that
checkout, run:

.. code-block:: bash

    export PYPEIT_DEV="$PWD"
    python -m test_scripts.stage_4most_lrsb
    export PYPEIT_4MOST_FIXTURE=1
    export PYPEIT_4MOST_TRACE="$PWD/REDUX_OUT/vista_4most_lrsb_red/OB5148227/qmost_trace.npz"
    unset PYPEIT_4MOST_APERTURE_SCALE
    ./pypeit_test reduce -s vista_4most_lrsb_red/OB5148227

Staging prepares the raw files and builds the profile flat from the
daytime lamp exposure. It also installs the fiber trace map and slit
geometry, the ThAr/Fabry–Pérot wavelength solution and tilt model, and
relative twilight throughput. Keep calibration reuse enabled so PypeIt
reads these inputs. Use a fresh reduction directory to build the bias
and arc from the raw biases and ThAr exposures.

PypeIt uses the assigned sky fibers to model the sky and writes boxcar
and optimal spectra in the ``spec1d`` product. The spectra give relative
electron counts on an observed-frame wavelength grid.

Optional aperture normalization
-------------------------------

For bright, isolated science fibers, set
``PYPEIT_4MOST_APERTURE_SCALE`` to the wide-aperture-to-boxcar count
ratio measured on a separate training exposure. The adapter scales the
optimal counts to match the corrected boxcar continuum over 844–886 nm
and records the supplied scale as ``APERSCL``.

In the held-out commissioning exposure (OB 5148408), the median
continuum residual relative to a wide aperture improved from −4.35% to
−0.04% across 24 stars. Count uncertainties are conditional on the
applied scale.

Separate relative-response product
----------------------------------

The commissioning analysis used SDSS BOSS spectra to derive a relative
response over 844–886 and 895–930 nm in vacuum. It is applied separately
after the standard PypeIt reduction. See the
`response validation <https://github.com/pypeit/PypeIt/pull/2257>`_ for
the comparison and details of the corrected FITS product.

.. _Development Suite fixture: https://github.com/pypeit/PypeIt-development-suite/pull/447
