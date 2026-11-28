/*
 * (c) Copyright 2023 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#pragma once

#include <corsika/media/IRefractiveIndexModel.hpp>
#include <corsika/media/IRefractivityModelExport.hpp>

namespace corsika {

  /**
   * Density-scaled refractive index with a specified reference n and density.
   * The reference density is supplied explicitly at construction. All layers of
   * one atmosphere must receive the same reference density and refractive index.
   */
  template <typename T>
  class GladstoneDaleRefractiveIndex : public T, public IRefractivityModelExport {

    double const
        referenceRefractivity_; ///< The constant reference refractive index minus one.
    InverseMassDensityType const
        referenceInvDensity_; ///< The fixed inverse density of the reference atmosphere.

  public:
    /**
     * Construct a GladstoneDaleRefractiveIndex.
     *
     * Uses n(x)-1 = (referenceRefractiveIndex-1) * rho(x) / referenceDensity.
     * The reference pair normally describes the complete atmosphere at sea level.
     *
     * @param referenceRefractiveIndex Refractive index at the common reference.
     * @param referenceDensity Finite positive density at that same reference,
     * obtained from the complete atmosphere, not from this layer's extrapolation.
     */
    template <typename... Args>
    GladstoneDaleRefractiveIndex(double const referenceRefractiveIndex,
                                 MassDensityType const referenceDensity, Args&&... args);

    /**
     * Evaluate the refractive index at a given location.
     *
     * @param  point    The location to evaluate at.
     * @returns    The refractive index at this point.
     */
    double getRefractiveIndex(Point const& point) const override;

    /// Copy the reference refractivity and inverse density as separate factors.
    [[nodiscard]] RefractivityModelParameters exportRefractivity() const override;

  }; // END: class GladstoneDaleRefractiveIndex

} // namespace corsika

#include <corsika/detail/media/GladstoneDaleRefractiveIndex.inl>
