# CPU, CUDA and HIP validation

Validation date: 2026-12-02. The [direct C7 comparison](VALIDATION.md) checks
the propagation physics. The checks below exercise the integrated C8 native
and Kokkos implementations, including regression coverage of flat propagation.
All listed final test runs passed without skipped cases.

| Backend | Checks | Result |
|---|---|---|
| OpenMP CPU | Six test programs: native spherical propagation, native radio regression, Kokkos spherical projection, flat projection, accumulation and antenna layout | Passed |
| CUDA, RTX 4060 Laptop GPU | Five test programs: native spherical reference plus Kokkos spherical projection, flat projection, accumulation and antenna layout | Passed |
| HIP, Z100L / gfx906 | Kokkos spherical projection, complete original flat-projection regression, native spherical reference and actual CRA1.5 table comparison | Passed |

OpenMP and CUDA candidate libraries and applications were rebuilt without
reusing the old radio ABI. Device code and tests used Release `-O3`. The large
application translation unit used an additional `-O0 -g0` for compile/link and
CLI checks; these application builds were not full-shower performance tests.
The HIP check was a separate test harness using the candidate's unchanged
numerical sources, DTK 22.10.1 and Kokkos 4.7.3. It was not a full HIP application
rebuild or deployment.

Selected assertion counts are recorded in [backend_validation.json](backend_validation.json).
On each of the three Kokkos execution spaces, spherical projection passed
361,128 assertions and the complete flat-projection test passed 1,652,428.
The native spherical reference passed 650 assertions on CPU. Layout and
accumulator tests also passed on OpenMP and CUDA.

## Actual meteorological profile on HIP

The same CRA1.5 summer-night table used in the C7 comparison was loaded on HIP.
Both `nearest` and `linear` were tested over 207 paths each, including inclined,
tangent, radial-turning, short-distance and table-boundary cases. The additional
test passed 226,833 assertions. Maximum host/device excess-delay differences
were 8.141e-12 ns (`nearest`) and 8.135e-12 ns (`linear`). These are consistency
residuals between implementations of the same computation, not claims about
absolute physical accuracy. Accuracy against an independent fine integral is
reported separately in the C7 comparison.

## HIP optimization limitation

An initial temporary harness appended `-O1` to the Release flags and failed
with a GPU VM fault in an existing flat table-edge/homogeneous-mode test.
A reduced metadata-only diagnostic also failed with that configuration;
the same diagnostic passed with Release `-O3`. This narrows the failure to
the tested DTK/build combination but does not establish a compiler root cause.

The final Release `-O3` run reran the complete original test, including the
previously failing case, and all four final programs passed. No numerical
implementation, fixture, tolerance or test case was changed to obtain that
result. The failed runs and diagnostic logs remain in the private validation
archive. **This validation supports the tested Release configuration; it does
not establish support for the temporary `-O1` configuration.**

## Scope and deployment

No new shower simulation was started. The tests validate propagation delays,
fixed-track projections and the listed regressions, not full C7/C8 shower
waveform equivalence or acceptance of every intended production node.
The public and private candidates share the checked spherical numerical
implementation; the private production entry point additionally retains the
campaign's atmosphere, magnetic field and EM accounting settings.

The application default remains `flat`. Campaign conditions explicitly select
`--radio-propagator curved` for shower zenith greater than 68 degrees and
`--radio-propagator flat` otherwise. This selection is independent of local
`nearest`/`linear` refractivity lookup. Formal production remains paused pending
review of the conditions and deployment of the validated candidate.
