/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <corsika/modules/radio/RadioPropagationOptions.hpp>
#include <corsika/modules/radio/propagators/SphericalRefractivity.hpp>

namespace corsika::kokkos::radio {
  /** Host-owned production refractivity table, with selectable lookup and endpoint
   * extrapolation. spherical_ optionally selects radial heights and slant integrals.
   * A positive homogeneousRefractiveIndex_ selects n R/c instead;
   * the caller must ensure the complete ray remains in that uniform medium.
   * A firn particle-density snapshot does not provide a curved radio ray model. */
  struct FlatAtmosphereRadioSnapshot {
    /** Zero retains the released atmospheric lookup. Positive values opt in
     * to exact homogeneous propagation (n R/c), with no altitude table.
     * The caller must ensure every entire ray stays in that homogeneous medium.
     */
    double homogeneousRefractiveIndex_{};
    double minimumHeightM_{};
    double maximumHeightM_{};
    double stepM_{};
    double inverseStepPerM_{};
    double slopeRefractivityLower_{};
    double slopeIntegratedRefractivityLower_{};
    double slopeRefractivityUpper_{};
    double slopeIntegratedRefractivityUpper_{};
    std::vector<double> refractivity_{};
    std::vector<double> integratedRefractivity_{};
    ::corsika::radio::RefractivityInterpolation interpolation_{
        ::corsika::radio::RefractivityInterpolation::Nearest};
    /** Opt-in spherical geometry. When enabled, integratedRefractivity_ stores
     * the 2D slant integral instead of the legacy flat vertical integral. */
    ::corsika::radio::SphericalRefractivityGeometry spherical_{};
  };
} // namespace corsika::kokkos::radio
