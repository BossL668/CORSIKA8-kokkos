/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

namespace corsika::kokkos::radio::atmosphere {
  template <typename TEnvironment, typename TCoreasDetector, typename TZhsDetector>
  RadioConfig make_spherical_radio_config(
      TEnvironment const& environment, Point const& upperLimit, Point const& lowerLimit,
      LengthType step, TCoreasDetector const& coreasDetector,
      TZhsDetector const& zhsDetector, bool coreasEnabled, bool zhsEnabled,
      ::corsika::radio::RefractivityInterpolation interpolation) {
    auto const cs = environment.getCoordinateSystem();
    auto radial = ::corsika::radio::makeSphericalRefractivityTable(
        environment, upperLimit, lowerLimit, step, Point(cs, 0_m, 0_m, 0_m),
        constants::EarthRadius::Mean, interpolation);
    RadioConfig config;
    config.enabled_ = coreasEnabled || zhsEnabled;
    config.coreasEnabled_ = coreasEnabled;
    config.zhsEnabled_ = zhsEnabled;
    auto& table = config.propagation_;
    table.spherical_ = radial.geometry_;
    table.minimumHeightM_ = radial.geometry_.minimumHeightM_;
    table.maximumHeightM_ =
        table.minimumHeightM_ + (radial.refractivity_.size() - 1) * step / 1_m;
    table.stepM_ = step / 1_m;
    table.inverseStepPerM_ = 1. / table.stepM_;
    table.interpolation_ = interpolation;
    table.refractivity_ = std::move(radial.refractivity_);
    table.integratedRefractivity_ = std::move(radial.integrals_);
    if (coreasEnabled)
      config.coreasObservers_ = snapshot_detail::make_observers(coreasDetector, cs);
    if (zhsEnabled)
      config.zhsObservers_ = snapshot_detail::make_observers(zhsDetector, cs);
    return config;
  }
} // namespace corsika::kokkos::radio::atmosphere
