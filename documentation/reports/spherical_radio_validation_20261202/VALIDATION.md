# Direct C7/CoREAS comparison of spherical radio propagation

The production C8 spherical propagation implementation was checked against the
installed CORSIKA 7.8050 CoREAS implementation on 2026-12-02. **The C8 result is
consistent with the same spherical straight-ray optical-path integral.** It is
not intended to reproduce C7's tabulation roundoff bit for bit.

This comparison executes the original C7 routines. It does not replace C7 with
an independently written integrator. A separate, finer quadrature is also used
to identify which numerical approximation accounts for a discrepancy.

## What was executed

Seven propagation/interpolation/geometry methods were extracted verbatim from
the locally installed `TPlotter.cc`, together with its original curved-table
initialization body. The original C7 `ThreeVector` implementation was compiled.
A thin adapter supplied observer storage, original member types and initial
conditions, without reimplementing the optical algorithms. In particular, C7
retained its 10,000 tan-angle bins, spacing 0.006, float primitive table and
float observer-to-Earth intersection distances. Its midpoint fallback retained
the original minimum of 25 steps and maximum step length near 5 km.

The C8 header implementation came from the integrated 169-antenna production
candidate. The same 1 m CRA1.5 summer-night refractivity samples were passed to
both implementations. Input file SHA-256:
`8a99046425b1bf4344577132d42d9fa8750d28632d352ea2ef15853ee07b86e7`.

C7 locally interpolates refractivity linearly, so the primary comparison uses
C8 `linear` with C7. C8 `nearest`, which remains the proposed campaign setting,
was evaluated separately. Interpolation-policy differences are not labelled as
errors in the spherical-geometry algorithm.

The algorithm comparison uses identical endpoints and C7's Earth radius
6,371,315 m in both implementations. C8's default radius is 6,371,000 m; its
effect is recorded separately using matched source/observer altitudes and
local ray angles. The shared light speed is 299,792,458 m/s.

## Coverage and measured differences

There are **275 path comparisons**: 221 axial/special paths and 54 offset-observer
paths. The standard matrix spans observer altitude 2650 m, source altitudes
3–100 km, and local ray zenith angles 30–90 degrees. Additional paths cover
millimetre/short separations, half-metre lookup boundaries, all four intended
production curved angles, near-horizontal and radial-turning paths, density
layer/25 km extension boundaries, the atmospheric top, and azimuth rotations.

Offset observers lie 0.5, 1.5 and 3 km from the core on the horizontal plane
z=2650 m. Their radial heights are computed from their actual positions; z is
not substituted for radial altitude. Source azimuths 0/90 degrees, source
altitudes 3/20/100 km, and ray angles 69.518801/75/89 degrees are covered.

| Comparison | Maximum absolute difference (ns) |
|---|---:|
| C8 linear − actual C7, all 221 axial/special paths | 0.029243 |
| C8 linear − actual C7, four production angles and 3–100 km sources | 0.014370 |
| C8 linear − actual C7, 75-degree paths | 0.001753 |
| C8 linear − actual C7, offset observers | 0.009608 |
| C8 linear − independent fine integral, all 275 paths | 0.000006749 |
| Independent reference convergence, 5 m versus 2.5 m spacing | 0.000000032631 |
| C8 nearest − C8 linear, all axial/special paths | 0.000240103 |

For the 36 combinations of the four actual production curved angles and nine
source altitudes, the maximum C8-linear versus independent-reference residual
is 4.30e-9 ns. These values describe this test set, not a universal error bound.
The residuals in this narrow-angle subset are smaller than the measured
reference-convergence variation. They must not be interpreted as an absolute
accuracy claim at the 1e-9 ns scale; the convergence check limits that inference.

The largest C7 differences arise from its coarser angular tabulation and
primitive accumulation. The independent fine integral agrees with C8 much more
closely. Exact reproduction of the C7 float table would reproduce those
numerical approximations as well; it is not required for the same physical
straight-ray integral. C8's maximum residual against the independent reference
passed the prescribed 0.002 ns gate, one hundredth of the proposed 0.2 ns time
bin. Reference convergence passed the 0.0002 ns gate. All recorded values are
finite. These gates apply to propagation delays, not to full-shower waveforms.

The separate default-radius experiment gives a maximum excess-delay change of
0.016701 ns for the extended turning-ray set; in the four production-angle
matrix it is at most 0.000015616 ns. Radius effects are not included in the
matched-geometry C7 comparison above.

![Delay differences, full angular range and production-angle zoom](c7_c8_delay_comparison.png)

The horizontal axis is the **local ray zenith angle at the observer**, not a
different simulated shower for each point. C7's shower-zenith flag is set to
75 degrees when testing its curved algorithm, allowing a common comparison at
all ray angles. Lines connect tested points as visual guides. The lower panels
show the 68–75 degree region. Source-altitude colours are shared across panels.

## Threshold and implementation scope

A separate direct execution verifies C7's actual condition: `CURVED` plus
shower zenith **greater than or equal to 68 degrees** selects curved propagation.
The requested campaign rule is **strictly greater than 68 degrees**. The fixed
campaign axis has no point at exactly 68 degrees, so this distinction changes
none of its entries. Curved selection covers its four points
69.518801, 71.364911, 73.191168 and 75 degrees.

The checked physics is a straight ray through a radially stratified refractivity
field. Neither this C7 path nor the C8 implementation performs refractive ray
bending. This probe does not test complete C7 showers, antenna fluence
normalization, device memory safety, arbitrary discontinuous optical profiles,
or transport through solid Earth. The separate [CPU/CUDA/HIP checks](BACKENDS.md)
and their tested build configurations are recorded alongside this report.

The aggregate [summary](summary.json) and [PDF figure](c7_c8_delay_comparison.pdf)
contain no C7 source code or meteorological input table. Extracted C7 source and
the licensed local installation remain in the private verification workspace;
they are not distributed with this report. The private manifest records all
source fragments, line ranges, compiler arguments, input/output hashes and the
successful probe exit status.
