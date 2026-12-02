Spherical atmospheric radio propagation
=======================================

The air-shower application accepts ``--radio-propagator curved`` with either
``--radio-backend cpu`` or ``--radio-backend kokkos``. It uses the same
spherically stratified refractivity profile as the environment, supplied by
Gladstone--Dale scaling or ``--refractivity-file``. The existing ``flat`` default,
native ``numerical`` option, particle transport, emission formulae, time windows,
homogeneous-medium and firn propagation paths keep their existing selections.

For example, add the following to an air-shower command::

   --radio-propagator curved --radio-refractivity-interpolation linear

``linear`` gives continuous local interpolation, as in C7/CoREAS. The existing
``nearest`` policy is also accepted and remains the application default. The
choice applies to both local indices and the profile used for the slant integral.
This module introduces no automatic switch at 68 degrees: selecting ``curved``
uses spherical geometry at every zenith angle.

Physical definition
-------------------

For a source :math:`\mathbf{x}_s`, observer :math:`\mathbf{x}_o`, Earth center
:math:`\mathbf{c}`, radius :math:`R`, and path length
:math:`L=|\mathbf{x}_o-\mathbf{x}_s|`, define

.. math::

   h(s)=|\mathbf{x}_s+s\hat{\mathbf{u}}-\mathbf{c}|-R,
   \quad \hat{\mathbf{u}}=(\mathbf{x}_o-\mathbf{x}_s)/L,

   t_{\rm prop}=\frac{L}{c}+\frac{1}{c}\int_0^L[n(h(s))-1],ds.

Local source and observer indices use their radial heights. Vacuum travel time
is evaluated separately from the small refractive correction. The native
``SignalPath.average_refractive_index_`` is the path average, consistent with
the propagation time. Emission and reception directions remain straight.

This is the physical prescription implemented by C7 7.8050 CoREAS in
``TPlotter::GetEffectiveRefractiveIndexBetween`` and
``GetNumericallyIntegratedRefractiveIndexBetween`` when curved propagation is
active. C7 switches from its planar approximation at a shower zenith of 68
degrees, uses a table in tangent of zenith angle, and falls back to midpoint
integration for unsupported rays. This implementation independently evaluates
the same line integral; its table coordinates, precision and quadrature differ.
It is therefore not intended to reproduce C7's tabulation roundoff bit for bit.

An additional `direct C7 comparison report
<https://github.com/BossL668/CORSIKA8-kokkos/blob/CORSIKA8-kokkos/documentation/reports/spherical_radio_validation_20261202/VALIDATION.md>`_ records execution of
the original C7 routines on 275 matched paths, including displaced ground
observers. It separates interpolation choices and Earth-radius conventions from
the numerical propagation comparison. The report distributes only aggregate
results and figures, not the licensed C7 source or meteorological input table.

This model assumes radial symmetry. It does not include ray bending, reflection,
terrain occultation or lateral atmospheric variations. A straight path crossing
solid Earth is outside the atmospheric use case; this propagator is not an
Earth-transmission model.

Tables and fallback
-------------------

``TabulatedSphericalAtmospherePropagator`` samples the actual environment on a
radial column. Limit points are interpreted as radii, including the existing
1 km lower guard. The air application supplies a sea-level lower bound for an
external input file. Unlike the flat path, an inclined injection point's
Cartesian z coordinate is not mistaken for its radial height.

The application uses the C8 mean Earth radius and an Earth center at the
environment coordinate origin. The standalone native constructor also accepts an
explicit center and radius. Kokkos snapshots store the center explicitly and use
positions in the environment frame.

Let :math:`r_0` be the lowest sampled radius, and :math:`\mu_0` the outward ray
cosine at that radius. For impact parameter
:math:`b=r_0\sqrt{1-\mu_0^2}`, the precomputed primitive is

.. math::

   F(\mu_0,h)=\int_{h_{\min}}^h [n(h')-1]
       \frac{R+h'}{\sqrt{(R+h')^2-b^2}}\,dh'.

Regular monotonic rays evaluate the difference of two primitives. The default
table has 1025 cosine samples between 0.02 and 1, and approximately 20 m radial
spacing for the primitive. Local refractivity retains the application's 1 m
grid. The builder integrates each original height cell; it does not downsample
the refractivity to 20 m. The primitive uses cubic interpolation in cosine and
cubic Hermite interpolation in height, with derivatives from the local profile.
The arrays use double precision, approximately 47 MB for a 113 km column.

Paths shorter than 100 m, paths turning in radius, rays that do not intersect
the lower reference sphere, angles outside the integral grid, and endpoints
outside the integral table use composite eight-point Gauss--Legendre integration
along the actual straight line. The maximum interval is 1 km. Only these paths
require numerical integration at evaluation time. Below/above the height table,
the first/last ten bins set a linear extrapolation slope, with ``n-1`` floored
at zero. Prefer a profile covering the full physical path; extrapolation is not
a substitute for meteorological data.

The host table constructor exposes radial stride and angular sample count;
``SphericalRefractivityGeometry.fallbackStepM_`` controls fallback quadrature.
The standard settings are checked for atmospheric profiles, not arbitrary
sharp optical interfaces. Such inputs require a convergence study or another
propagation model.

Implementation and verification
-------------------------------

``SphericalRefractivity.hpp`` contains the numerical view used by native and
device code; ``SphericalRefractivityTable.hpp`` builds the owned host arrays.
``SphericalAtmosphereConfig.hpp`` exports them to the existing radio accumulator.
The arrays are uploaded once, and are included in memory-budget calculations.
Cooperative merging rejects different spherical geometries or lookup policies.

``tests/modules/testSphericalRadio.cpp`` compares delays with an independent
long-double integration of an exponential atmosphere, covering 0--92 degree
rays, sea-level and elevated observers, short paths, reversed paths, turning
rays, vacuum and constant-index limits, invalid inputs, and convergence.
``testSphericalRadioProjection`` checks actual GD and independent-table native
CoREAS/ZHS output against Kokkos, including nearest/linear lookup and floating/
fixed-point accumulation, 15/75/85/89 degree tracks, 0.2 ns bins and 500 ns windows.
The existing flat and homogeneous projection/accumulation tests remain regression
checks; no reference physics expressions were changed for this new model.

The legacy decision-replay tape format cannot represent a spherical table.
Combining its output option with ``curved`` fails explicitly, so a replay cannot
silently reinterpret a curved run as flat. Ordinary shower output records
``radio_propagator: curved`` in the simulation timing configuration.
