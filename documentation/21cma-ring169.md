# 21CMA ring layout: 169 antennas

Select `--antenna-pattern 21cma-ring169` in `c8_air_shower`, with one fixed
`--energy` in GeV. The layout uses one core and eight arms, each containing
5 inner, 12 dense and 4 outer positions. It is constructed on the host and
supplies the same coordinates to native CPU, OpenMP, CUDA and HIP backends.
An explicit `--antenna-file` retains precedence. Generic radius, arm-spacing
and adaptive-count controls do not change this fixed layout.

The separate `21cma-test161` mode and its 2026-11-30 radius coefficients remain
unchanged so that earlier results can be reproduced. No atmospheric model,
particle transport, radio propagation, waveform grid or backend is selected
by the new layout mode.

The 21CMA production campaign selects `--radio-propagator curved` for primary
zenith angles strictly greater than 68 degrees and `--radio-propagator flat`
otherwise. This is an explicit per-event launch condition; neither the layout
nor the application silently switches modes, and the application default stays
`flat`. On the fixed 30--75 degree, twenty-interval cos(zenith) grid, the curved
points are indices 17--20: approximately 69.518801, 71.364911, 73.191168 and
75 degrees. See [spherical radio propagation](spherical_radio_propagation.rst)
for the straight-ray spherical-atmosphere model and its validation.

## Radius guide and limits

For zenith theta in radians and total primary energy E in GeV:

```text
R [m] = max(0,
    2.2294298161867387 * exp(3.962576813858599 * theta)
    + 35.86204176384254
    - 13.151816571326925 * log10(E / 1e8))
```

Equivalently, the exponent coefficient is `0.06916001226501901` when theta is
in degrees. Coefficients are frozen from the 2026-12-02 geometrical radius
review. R describes the shower-plane cone radius inferred from resolved Xmax
geometry; it is a sampling guide, not a frequency-dependent radio-fluence peak.

The fitted sample comprises proton showers at 21CMA, 2650 m above sea level,
with CRA1.5 summer-night density and the independent meteorological refractivity
profile. Its angle/energy domain is 41.079914699013 to 75 degrees and 1e7 to 1e9
GeV (1e16 to 1e18 eV). The layout accepts 30 to 75 degrees and 1e7 to 1e10 GeV
to support the planned campaign, and the application warns when used outside
the fitted domain or for a different primary species. These accepted inputs
are extrapolations; no additional high-energy or iron calibration is implied.

The campaign must apply its own energy-dependent zenith selection. This module
does not establish whether a shower is sufficiently developed at the ground.
The underlying fit and residual snapshot are archived in
`analysis_jobs/21cma_site161_test_20261130/radius_review_20261202/` in the study
workspace; they are not a runtime dependency of this module.

## Radial sampling

All distances below are shower-plane metres. Let

```text
L = max(5.5, R - max(120, 0.50*R))
U = R + max(80, 0.30*R)
```

When `L/6 >= (U-L)/11`, place the five inner samples at `j*L/6`, for
`j = 1,...,5`, and twelve dense samples at `L+j*(U-L)/11`, for `j = 0,...,11`.
Zero and L are interval endpoints; neither is duplicated by the inner samples.

When `L/6 < (U-L)/11`, merge the two regions and place all seventeen samples
at `j*U/17`, for `j = 1,...,17`. This avoids a narrower inner spacing than the
dense spacing and keeps all five inner and twelve dense positions. The core
appears only once in the entire array. The two constructions coincide at the
merge threshold.

Four outer samples preserve the spacing rule of the previously prepared wide
161-point proposal, evaluated with the new R. Define

```text
L0 = max(5.5, R - 60)
U0 = R + 40
Rout0 = U0 + max(60, U0-L0, 0.5*R)
s0 = (U-L)/10
if L/6 < s0: s0 = U/16
s = max(s0, (Rout0-U)/5.5)
outer radii = U + s*[1, 2.25, 3.75, 5.5]
```

Successive outer gaps from U are `s*[1, 1.25, 1.5, 1.75]`: all are at least
as wide as the current dense spacing, and the last observer reaches at least
Rout0. Adding the twelfth dense sample does not shrink this outer rule. The
new radius coefficients change coordinates; old coordinates are retained only
by the old layout mode. There are 32 outer antennas and exactly 169 antennas
overall. Counts are fixed and area varies with direction and energy.

## Projection and ordering

The eight arm angles in the shower plane are 0, 45, ..., 315 degrees in the
`v x B`, `v x (v x B)` basis. For unit vectors e1/e2 and downward shower
direction v, a shower-plane point q projects to the horizontal observer plane:

```text
q = r * (cos(psi)*e1 + sin(psi)*e2)
p_ground = core + q - (q_up/v_up)*v
```

Index 0 is the shared core, followed by increasing radius and then arm angle.
Ground north/west coordinates are offsets from the core. Up is the specified
observation height above the C8 Earth-radius origin. Inverse projection recovers
the circular shower-plane sampling; the ground footprint stretches for inclined
showers. The module does not follow local terrain.

## Verification

The module tests cover all sixteen planned 0.2-decade energy bins, the accepted
angle limits, multiple azimuths, unique positions, inverse-projected radii,
both merge branches, retained inner samples, outer gaps and coverage, input
validation and independence from generic layout controls. Existing layout
tests remain in place. Application and device execution must be validated with
the final production build before the campaign is launched.
