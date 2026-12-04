Atmospheric refractivity
=======================

The air application supports either Gladstone--Dale scaling with the selected
five-layer atmosphere or an independently supplied refractivity table.

Site and magnetic field
-----------------------

The geographic site is independent of the density and refractivity models.
``--site-latitude`` and ``--site-longitude`` specify degrees north and east,
respectively; ``--observation-level`` supplies the altitude in metres used for
IGRF evaluation as well as the observation plane. For example::

  --atmosphere USStdBK --observation-level 2650 \
  --site-latitude 42.93333333333333 --site-longitude 86.68333333333332 \
  --geomagnetic-model IGRF14 --geomagnetic-year 2027

Changing the density profile, refractivity table, or sea-level refractive index
does not select a different geographic site. The native and Kokkos paths use
the same field evaluated at that site. Latitude and longitude default to
42.5527 and 86.4153816422 degrees. IGRF altitude now follows the observation
level (default 0 m), replacing the previously fixed 2680.444195 m; specify
``--observation-level 2680.444195`` to reproduce the old IGRF evaluation height.
The default ``--geomagnetic-model constant`` retains its fixed field and does
not evaluate IGRF.

The integration regression ``tests/application_support/check_air_site.py``
accepts ``--binary`` (an OpenMP air application) and ``--output`` (a new test
directory). With PyYAML and the normal application runtime data configured,
it checks the recorded field against the 2650 m IGRF14 reference, changes
refractivity independently, and checks the default coordinates and altitude.
``--second-atmosphere`` additionally checks another density model, when
available in the application.

Gladstone--Dale
--------------

Without ``--refractivity-file``, all layers use the same reference density,
obtained before layer construction with
``get_atmosphere_sea_level_density(atmosphereId)``. The relation is
``n(h) - 1 = (n0 - 1) rho(h) / rho(0)``. USStdBK defaults to
``n0 = 1.000327``; ``--sea-level-refractive-index`` overrides it. Density
jumps present in the fitted model remain present in the refractivity.

Independent input table
-----------------------

``--refractivity-file profile.dat`` loads a text table with optional comments
introduced by ``#`` and four numeric columns: altitude in km above sea level,
density in g/cm³,
column depth in g/cm², and ``n - 1``. Only altitude and refractivity determine
this refractivity model. The file must cover sea level to the atmosphere top.
The reader reconstructs a 1 m grid by interpolating ``log(n-1)`` and evaluates
local values linearly within a metre. Native and Kokkos environment queries
consume the same loaded table. The original file is copied to the output.
This option bypasses GD scaling and excludes ``--sea-level-refractive-index``.

Radio propagation
-----------------

``--radio-propagator flat`` is the default. It uses straight propagation in a
flat-atmosphere approximation. The native CPU path additionally supports
``--radio-propagator numerical``, with straight-segment numerical integration
through the spherical atmosphere. This is not a bent-ray solver. Numerical
propagation is currently rejected by the Kokkos radio backend.

``--radio-propagator curved`` selects the spherical straight-ray model on both
native and Kokkos radio paths. Like C7/CoREAS's curved treatment, it evaluates
the height along the source--observer line using the Earth radius and integrates
``n(h)-1`` along that line. It uses precomputed slant integrals for ordinary
outward rays, with numerical integration for turning, near-horizontal or
out-of-table paths. It does not trace refracted, bent rays. The default remains
``flat``; no automatic zenith-angle switch is made. See
:doc:`spherical_radio_propagation` for the mathematical model, limits and tests.

``--radio-refractivity-interpolation nearest`` preserves the default radio
table lookup. ``linear`` enables the alternative continuous local lookup.
This selection affects the radio propagation lookup, separately from the
interpolation used when reading an independent atmospheric table.
