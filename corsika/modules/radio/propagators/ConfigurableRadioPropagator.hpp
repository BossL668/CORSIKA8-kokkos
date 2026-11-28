/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <corsika/modules/radio/RadioPropagationOptions.hpp>
#include <corsika/modules/radio/propagators/NumericalIntegratingPropagator.hpp>
#include <corsika/modules/radio/propagators/RadioPropagator.hpp>
#include <corsika/modules/radio/propagators/TabulatedFlatAtmospherePropagator.hpp>
#include <corsika/modules/radio/propagators/TabulatedSphericalAtmospherePropagator.hpp>

#include <variant>

namespace corsika {

  /**
   * Selects the radio propagation algorithm at construction time while
   * preserving the single propagator type required by RadioProcess.
   *
   * Flat mode is the released tabulated propagator. Numerical mode uses the
   * official NumericalIntegratingPropagator and therefore does not construct
   * a flat table. Curved mode samples the radial profile and tabulates spherical
   * straight-ray integrals. All modes use the environment refractive-index model.
   */
  template <typename TEnvironment>
  class ConfigurableRadioPropagator final
      : public RadioPropagator<ConfigurableRadioPropagator<TEnvironment>, TEnvironment> {
    using Base = RadioPropagator<ConfigurableRadioPropagator<TEnvironment>, TEnvironment>;
    using Flat = TabulatedFlatAtmospherePropagator<TEnvironment>;
    using Numerical = NumericalIntegratingPropagator<TEnvironment>;
    using Curved = TabulatedSphericalAtmospherePropagator<TEnvironment>;
    using SignalPathCollection = typename Base::SignalPathCollection;

  public:
    ConfigurableRadioPropagator(
        TEnvironment const& environment, Point const& upperLimit, Point const& lowerLimit,
        LengthType const step,
        radio::PropagationMode const mode = radio::PropagationMode::Flat,
        radio::RefractivityInterpolation const interpolation =
            radio::RefractivityInterpolation::Nearest,
        LengthType const numericalStep = 100_m);

    template <typename Particle>
    SignalPathCollection propagate(Particle const& particle, Point const& source,
                                   Point const& destination);

  private:
    std::variant<std::monostate, Flat, Numerical, Curved> implementation_;
  };

} // namespace corsika

#include <corsika/detail/modules/radio/propagators/ConfigurableRadioPropagator.inl>
