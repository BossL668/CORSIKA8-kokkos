/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <corsika/modules/radio/propagators/SphericalRefractivity.hpp>
#include <corsika/framework/geometry/Point.hpp>
#include <corsika/framework/core/PhysicalConstants.hpp>
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <vector>

namespace corsika::radio {
  /** Host-owned radial profile and precomputed spherical straight-ray integrals.
   * No Kokkos dependency. Build once per environment, then upload the two arrays
   * for a device. The environment must be spherically stratified about center.
   */
  struct SphericalRefractivityTable {
    SphericalRefractivityGeometry geometry_{};
    std::vector<double> refractivity_{};
    std::vector<double> integrals_{};

    SphericalRefractivityView view() const {
      return {geometry_, refractivity_.data(), integrals_.data()};
    }

    /** Sampled nonnegative n-1, with at least eleven equally spaced heights.
     * integralStride sets the radial spacing in multiples of heightStepM;
     * cosineCount sets the slant-integral angular grid, including both ends.
     */
    SphericalRefractivityTable(
        std::vector<double> refractivity, double minimumHeightM, double heightStepM,
        double radiusM, std::array<double, 3> centerM = {},
        RefractivityInterpolation interpolation = RefractivityInterpolation::Linear,
        std::size_t integralStride = 20, std::size_t cosineCount = 1025);
  };

  template <typename TEnvironment>
  SphericalRefractivityTable makeSphericalRefractivityTable(
      TEnvironment const& environment, Point const& upperLimit, Point const& lowerLimit,
      LengthType step, Point const& center, LengthType radius,
      RefractivityInterpolation interpolation = RefractivityInterpolation::Linear);
} // namespace corsika::radio

#include <corsika/detail/modules/radio/propagators/SphericalRefractivityTable.inl>
