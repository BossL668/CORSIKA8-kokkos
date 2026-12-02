# CORSIKA 8 Applications

This directory contains standard applications which are typical for astroparticle physics solutions.
Select the environment, physics models and propagation mode required for the study;
the applicable limitations are documented in the backend guide.

For example, `c8_air_shower.cpp` would be a similar binary to what would be built by CORSIKA 7 and will simulate
air showers in a curved atmosphere.

`c8_ice_cascade.cpp` provides the homogeneous-ice application, and
`c8_firn_cascade.cpp` provides the stratified firn application. They share the
library adapters in `corsika/kokkos/application/cascade`, with scene policies
under `atmosphere`, `ice` and `firn`. Applications retain the native process
sequence and `EAS.run()` entry; backend implementation belongs in the library.

All three native binaries are installed in the selected prefix's `bin` directory.
See [installation](../README.md) and [backend and scene options](../documentation/kokkos.rst).

## Generated radio antenna layouts

`c8_air_shower` generates observer positions with the host-only
`corsika/kokkos/radio/AntennaLayout` module when `--antenna-file` is not
specified. The default `--antenna-pattern starship` reproduces the Python
simulationtool star pattern (8 arms and 30 radial values, 240 positions).
Available alternatives are `dense` (24 arms, 720 positions), `adaptive` (15°
sampling around the empirical Cherenkov radius and sparse 8-arm inner/outer
zones), `one-arm`, and `none`. Site-specific alternatives are
[`21cma-test161`](../documentation/21cma-test161.md), which preserves the earlier
test layout, and [`21cma-ring169`](../documentation/21cma-ring169.md), which uses
the 2026-12-02 energy-dependent geometrical radius guide with five inner,
twelve dense and four outer samples per arm plus one shared core. Supply a
fixed `--energy` in GeV; the guide's calibration and extrapolation limits are
documented with the layout.

For example, the adaptive layout can be selected with:

```text
c8_air_shower --antenna-pattern adaptive --antenna-max-radius 500 \
  --antenna-ring-half-width 40 --antenna-ring-radial-count 13 \
  --antenna-sparse-radial-count 4
```

The generated North and West coordinates are metre offsets from the shower core
in the application's local NWU frame. The generated Up coordinate is the
absolute height above the C8 Earth-radius origin and is set to
`--observation-level`. An explicit `--antenna-file` takes precedence; its rows
retain the existing three-column `north_m west_m up_m` application format. The
layout is constructed on the host before observer registration and is shared by
CPU and Kokkos radio backends. The legacy `--ring` option remains available
when no `--antenna-pattern` is specified.
