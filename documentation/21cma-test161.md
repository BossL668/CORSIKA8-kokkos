# 21CMA proton test layout: 161 antennas

Select `--antenna-pattern 21cma-test161` in `c8_air_shower`. Supply a fixed proton
energy through `--energy` in GeV, zenith between 15 and 75 degrees, and the desired
azimuth and magnetic field. This experimental layout is calibrated for 21CMA at
2650 m above sea level with its CRA1.5 summer-night atmosphere and independent
meteorological refractivity. It does not select or modify atmospheric models,
propagation algorithms, particle cuts, or radio grids.

One shared core and 20 positive radii on eight arms give exactly 161 observers.
The host constructs the same positions for native, OpenMP, CUDA, and HIP radio.
Existing modes and the default `starship` selection are unchanged. Generic antenna
radius, arm-spacing and adaptive-count options do not change this fixed layout.
An external `--antenna-file` continues to take precedence.

## Provisional radius guide

For zenith theta in radians and total proton energy E in GeV:

```
R [m] = max(0,
    3.685845307461181 * exp(3.599177991784224 * theta)
    + 14.342220480853626
    - 19.89970517132409 * log10(E / 1e8))
```

The accepted energy range is 1e7 to 1e9 GeV (1e16 to 1e18 eV). Coefficients are
frozen on 2026-11-30. They describe a geometrical shower-plane cone radius from
resolved shower maxima, not a frequency-dependent fluence peak. The robust fit
uses medians in populated energy/zenith bins, with equal bin weights.

Of 628 accepted events, six ground-limited or unresolved maxima are excluded;
509 events constrain the fit and 113 at 1e16.6 eV form an independent holdout.
The holdout median absolute error is 9.06 m and its 90th percentile is 21.93 m.
These observed residuals are not confidence limits for future showers.
The highest calibration energy at this snapshot is 1e8 GeV: the 1e9 GeV layout is
an extrapolated test. Zero-radius clipping is a sampling convention near ground.
The guide is not calibrated for iron, other sites, or different atmospheres.

## Radial sampling

Let `L = max(5.5 m, R - 60 m)` and `U = R + 40 m`.

- Normal inner samples: `j*L/6`, `j = 1,...,5`. Dense samples:
  `L + j*(U-L)/10`, `j = 0,...,10`.
- If `L/6 < (U-L)/10`, merge the inner and dense regions. Use the 16 positive
  samples `j*U/16`, `j = 1,...,16`. Zero is the shared core, never repeated on
  an arm. This prevents the inner region from being denser than the ring region.
- Four outer samples: `U + f*W`, where `f = 0.1, 0.3, 0.6, 1` and
  `W = max(60 m, U-L, R/2)`. Successive gaps from U are `W/10`, `2W/10`,
  `3W/10`, `4W/10`. Retain the nominal L in W even after merging.

Thus each arm has either 5 inner + 11 dense + 4 outer samples or 16 dense + 4
outer samples. There are 32 outer antennas total. Counts and interval counts are
fixed; the covered area varies. R = 120 m is a continuous transition between the
normal and merged arrangements.

## Projection and ordering

In north/west/up coordinates, the downward shower velocity is
`v = (sin(theta) cos(phi), sin(theta) sin(phi), -cos(theta))`.
Set `e1 = unit(v x B)` and `e2 = unit(v x e1)`. For arm angle psi:

```
q = r * (cos(psi)*e1 + sin(psi)*e2)
p_ground = core + q - (q_up / v_up)*v
```

Projection is along the shower direction onto the horizontal observation plane.
Index 0 is the core; remaining indices traverse increasing radius then arm angles
0, 45, ..., 315 degrees. The ground footprint stretches with inclination; inverse
projection recovers the original circular sampling. Terrain-following heights
are outside this layout's scope.

## Validation

Unit tests span the 45 test directions/energies, checking counts, uniqueness,
inverse projection, merge behavior, outer spacing, input bounds and independence
from generic controls. Independent Python coordinates agree with C++ within
1e-8 m. Coordinate outputs of 75 existing-mode cases remain byte-identical.
Application smokes also check actual coordinates and finite nonzero waveforms.
Reduced-cost smoke cuts are separate from production settings.
