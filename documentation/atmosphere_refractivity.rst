Atmospheric refractivity
=======================

The air application supports either Gladstone--Dale scaling with the selected
five-layer atmosphere or an independently supplied refractivity table.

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
