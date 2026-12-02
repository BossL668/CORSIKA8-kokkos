/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

namespace corsika::kokkos::radio {

  /**
   * Radial/azimuthal antenna layouts supported by the air-shower application.
   *
   * ``Starship`` is the default eight-arm star layout used by the Python
   * simulationtool's star pattern.  ``Dense`` keeps the 15-degree arm spacing
   * of its 720-position dense pattern.  ``Adaptive`` keeps that spacing near
   * the empirical Cherenkov radius and uses eight arms elsewhere.
   */
  enum class AntennaPattern {
    Starship,
    Dense,
    Adaptive,
    OneArm,
    Cma21Test161,
    None,
    Cma21Ring169
  };

  struct AntennaPosition {
    // North and west are metre offsets relative to the shower core.  upM_ is
    // the observer height above the C8 Earth-radius origin, in metres.
    double northM_{};
    double westM_{};
    double upM_{};
  };

  struct AntennaLayoutConfig {
    AntennaPattern pattern_{AntennaPattern::Starship};
    double zenithRad_{};
    double azimuthRad_{};
    // Magnetic field in the application's Cartesian frame.  It is normalized
    // internally, so any non-zero unit is accepted.
    std::array<double, 3> magneticField_{1., 0., 0.};
    // Height of the horizontal observer plane above the C8 Earth-radius origin.
    double groundHeightM_{};
    double maxRadiusM_{500.};

    // Required by the energy-dependent 21CMA layouts. Total primary energy,
    // in GeV; the calibrated primary species is a proton.
    double primaryEnergyGeV_{};

    // Adaptive layout controls.  The defaults reproduce the validated Python
    // prototype: 4 inner, 13 ring, and 4 outer radii; 8/24/8 arms.
    double ringHalfWidthM_{40.};
    std::size_t ringRadialCount_{13};
    std::size_t innerRadialCount_{4};
    std::size_t outerRadialCount_{4};
    double ringAzimuthStepDeg_{15.};
    double sparseAzimuthStepDeg_{45.};

    // One-arm alternative from the Python simulationtool.
    double oneArmLengthM_{300.};
    std::size_t oneArmCount_{150};
  };

  /** Parse the command-line spelling used by c8_air_shower. */
  AntennaPattern parseAntennaPattern(std::string_view name);

  /** Return the canonical command-line spelling for a pattern. */
  std::string_view antennaPatternName(AntennaPattern pattern) noexcept;

  /**
   * Empirical Cherenkov-ring estimate used by the original simulationtool.
   * The input is a zenith angle in radians and the result is in metres.
   */
  double cherenkovRadius(double zenithRad) noexcept;

  /**
   * Provisional geometrical ring radius for the 21CMA proton test layout.
   * Accepts zeniths from 15 to 75 degrees and energies from 1e7 to 1e9 GeV.
   * The highest energy decade is extrapolated. See documentation/21cma-test161.md.
   */
  double cherenkovRadius21Cma(double zenithRad, double primaryEnergyGeV);

  /**
   * Geometrical ring-radius guide fitted on 2026-12-02 for the 169-antenna layout.
   * Accepts zeniths from 30 to 75 degrees and energies from 1e7 to 1e10 GeV.
   * Calibration covers proton showers at 41.0799 to 75 degrees and 1e7 to 1e9
   * GeV. The remaining accepted domain is extrapolation, not a validity claim.
   * See documentation/21cma-ring169.md.
   */
  double cherenkovRadius21Cma169(double zenithRad, double primaryEnergyGeV);

  /**
   * Construct a pattern in the local ground frame.
   *
   * Points are generated in the shower plane spanned by v x B and
   * v x (v x B), then projected to the horizontal plane.  This is the same
   * geometric operation as the Python cstrafo implementation, expressed
   * directly in the C8 local Cartesian frame.  No Kokkos object or device
   * allocation is required; the result is consumed by the host-side observer
   * construction before the cascade starts.
   */
  std::vector<AntennaPosition> makeAntennaLayout(AntennaLayoutConfig const& config);

} // namespace corsika::kokkos::radio
