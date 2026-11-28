/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

namespace corsika {
  template <typename TEnvironment>
  template <typename TParticle>
  typename TabulatedSphericalAtmospherePropagator<TEnvironment>::SignalPathCollection
  TabulatedSphericalAtmospherePropagator<TEnvironment>::propagate(
      TParticle const&, Point const& source, Point const& destination) const {
    auto const cs = Base::env_.getCoordinateSystem();
    auto const a = source.getCoordinates(cs), b = destination.getCoordinates(cs);
    auto const& g = table_.geometry_;
    double const ax = a.getX() / 1_m - g.centerM_[0];
    double const ay = a.getY() / 1_m - g.centerM_[1];
    double const az = a.getZ() / 1_m - g.centerM_[2];
    double const bx = b.getX() / 1_m - g.centerM_[0];
    double const by = b.getY() / 1_m - g.centerM_[1];
    double const bz = b.getZ() / 1_m - g.centerM_[2];
    auto const distance = (destination - source).getNorm();
    if (!(distance > 0_m) || !std::isfinite(distance / 1_m))
      throw std::invalid_argument(
          "spherical radio path requires distinct finite endpoints");
    auto const view = table_.view();
    double const excess = radio::sphericalExcessPath(view, ax, ay, az, bx, by, bz);
    double const ns = 1. + radio::sphericalRefractivity(
                               view, std::sqrt(ax * ax + ay * ay + az * az) - g.radiusM_);
    double const nd = 1. + radio::sphericalRefractivity(
                               view, std::sqrt(bx * bx + by * by + bz * bz) - g.radiusM_);
    auto const emit = (destination - source).normalized();
    return {SignalPath((distance + excess * 1_m) / constants::c,
                       1. + excess * 1_m / distance, ns, nd, emit, -emit, distance,
                       std::deque<Point>{source, destination})};
  }
} // namespace corsika
