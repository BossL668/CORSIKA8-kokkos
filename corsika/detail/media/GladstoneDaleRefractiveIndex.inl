/*
 * (c) Copyright 2023 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#pragma once

#include <corsika/media/IRefractiveIndexModel.hpp>
#include <cmath>
#include <stdexcept>

namespace corsika {

  template <typename T>
  template <typename... Args>
  inline GladstoneDaleRefractiveIndex<T>::GladstoneDaleRefractiveIndex(
      double const referenceRefractiveIndex, MassDensityType const referenceDensity,
      Args&&... args)
      : T(std::forward<Args>(args)...)
      , referenceRefractivity_(referenceRefractiveIndex - 1)
      , referenceInvDensity_([referenceDensity] {
        if (!std::isfinite(referenceDensity.magnitude()) ||
            !(referenceDensity > MassDensityType::zero())) {
          throw std::invalid_argument(
              "Gladstone-Dale reference density must be finite and positive");
        }
        return 1 / referenceDensity;
      }()) {}

  template <typename T>
  inline double GladstoneDaleRefractiveIndex<T>::getRefractiveIndex(
      Point const& point) const {
    return referenceRefractivity_ * (this->getMassDensity(point) * referenceInvDensity_) +
           1.;
  }

  template <typename T>
  inline RefractivityModelParameters GladstoneDaleRefractiveIndex<T>::exportRefractivity()
      const {
    return {RefractivityModelParameters::Kind::GladstoneDale, referenceRefractivity_,
            referenceInvDensity_};
  }

} // namespace corsika
