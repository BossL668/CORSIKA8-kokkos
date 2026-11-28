/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <corsika/kokkos/radio/RadioConfig.hpp>
#include <corsika/kokkos/radio/ObserverConversion.hpp>
#include <corsika/modules/radio/propagators/SphericalRefractivityTable.hpp>

namespace corsika::kokkos::radio::atmosphere {
  /** Export the same radial table used by TabulatedSphericalAtmospherePropagator.
   * The radial environment is centered on the coordinate origin, with C8's mean
   * Earth radius. No device allocation occurs until RadioAccumulator is created.
   */
  template <typename TEnvironment, typename TCoreasDetector, typename TZhsDetector>
  RadioConfig make_spherical_radio_config(
      TEnvironment const& environment, Point const& upperLimit, Point const& lowerLimit,
      LengthType step, TCoreasDetector const& coreasDetector,
      TZhsDetector const& zhsDetector, bool coreasEnabled = true, bool zhsEnabled = true,
      ::corsika::radio::RefractivityInterpolation interpolation =
          ::corsika::radio::RefractivityInterpolation::Linear);
} // namespace corsika::kokkos::radio::atmosphere

#include <corsika/detail/kokkos/radio/atmosphere/SphericalAtmosphereConfig.inl>
