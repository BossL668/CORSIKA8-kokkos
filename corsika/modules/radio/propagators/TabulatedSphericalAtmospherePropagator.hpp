/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <corsika/modules/radio/propagators/RadioPropagator.hpp>
#include <corsika/modules/radio/propagators/SphericalRefractivityTable.hpp>

namespace corsika {
  /** Straight rays through n(|x-center|-radius), as in the C7 curved-atmosphere
   * treatment. Intended for inclined air showers; also valid for vertical rays.
   * This is not a bent-ray solver. The caller supplies a radially symmetric
   * environment covering the sampled column (including the 1 km lower guard).
   */
  template <typename TEnvironment>
  class TabulatedSphericalAtmospherePropagator final
      : public RadioPropagator<TabulatedSphericalAtmospherePropagator<TEnvironment>,
                               TEnvironment> {
    using Base = RadioPropagator<TabulatedSphericalAtmospherePropagator<TEnvironment>,
                                 TEnvironment>;
    using SignalPathCollection = typename Base::SignalPathCollection;

  public:
    TabulatedSphericalAtmospherePropagator(
        TEnvironment const& environment, Point const& upperLimit, Point const& lowerLimit,
        LengthType step, Point const& center, LengthType radius,
        radio::RefractivityInterpolation interpolation =
            radio::RefractivityInterpolation::Linear)
        : Base(environment)
        , table_(radio::makeSphericalRefractivityTable(
              environment, upperLimit, lowerLimit, step, center, radius, interpolation)) {
    }

    template <typename TParticle>
    SignalPathCollection propagate(TParticle const&, Point const& source,
                                   Point const& destination) const;

    radio::SphericalRefractivityTable const& getTable() const { return table_; }

  private:
    radio::SphericalRefractivityTable table_;
  };
} // namespace corsika

#include <corsika/detail/modules/radio/propagators/TabulatedSphericalAtmospherePropagator.inl>
