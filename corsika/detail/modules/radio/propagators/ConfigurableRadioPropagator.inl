/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <type_traits>

namespace corsika {

  template <typename TEnvironment>
  inline ConfigurableRadioPropagator<TEnvironment>::ConfigurableRadioPropagator(
      TEnvironment const& environment, Point const& upperLimit, Point const& lowerLimit,
      LengthType const step, radio::PropagationMode const mode,
      radio::RefractivityInterpolation const interpolation,
      LengthType const numericalStep)
      : Base(environment) {
    if (mode == radio::PropagationMode::Numerical) {
      implementation_.template emplace<Numerical>(environment, numericalStep);
    } else if (mode == radio::PropagationMode::Curved) {
      implementation_.template emplace<Curved>(
          environment, upperLimit, lowerLimit, step,
          Point(environment.getCoordinateSystem(), 0_m, 0_m, 0_m),
          constants::EarthRadius::Mean, interpolation);
    } else {
      implementation_.template emplace<Flat>(environment, upperLimit, lowerLimit, step,
                                             interpolation);
    }
  }

  template <typename TEnvironment>
  template <typename Particle>
  inline typename ConfigurableRadioPropagator<TEnvironment>::SignalPathCollection
  ConfigurableRadioPropagator<TEnvironment>::propagate(Particle const& particle,
                                                       Point const& source,
                                                       Point const& destination) {
    return std::visit(
        [&](auto& implementation) -> SignalPathCollection {
          using Implementation = std::decay_t<decltype(implementation)>;
          if constexpr (std::is_same_v<Implementation, std::monostate>) {
            return {};
          } else {
            return implementation.propagate(particle, source, destination);
          }
        },
        implementation_);
  }

} // namespace corsika
