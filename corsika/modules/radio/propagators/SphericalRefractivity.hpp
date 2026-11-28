/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <corsika/framework/core/HostDevice.hpp>
#include <corsika/modules/radio/RadioPropagationOptions.hpp>
#include <cmath>
#include <cstddef>

namespace corsika::radio {

  /** Geometry of a radial refractivity profile and its slant-integral table.
   * Coordinates/lengths are metres in the environment frame. The angular
   * coordinate is the outward ray cosine at the lowest tabulated radius.
   * Zero cosineCount_ disables this optional propagation model.
   */
  struct SphericalRefractivityGeometry {
    double centerM_[3]{};
    double radiusM_{};
    double minimumHeightM_{};
    double heightStepM_{};
    double integralStepM_{};
    double minimumCosine_{0.02};
    double fallbackStepM_{1000.};
    std::size_t heightCount_{};
    std::size_t integralHeightCount_{};
    std::size_t cosineCount_{};
    RefractivityInterpolation interpolation_{RefractivityInterpolation::Linear};
  };

  /** Borrowed storage, accessible in the calling execution space.
   * refractivity_ contains n-1 on the height grid. integrals_ is row-major
   * [cosine][height], containing integral (n-1) ds in metres, starting at zero.
   */
  struct SphericalRefractivityView {
    SphericalRefractivityGeometry geometry_{};
    double const* refractivity_{};
    double const* integrals_{};
  };

  CORSIKA_HOST_DEVICE inline double sphericalRefractivity(
      SphericalRefractivityView const& table, double heightM);

  /** Excess optical path along a straight segment in a spherical atmosphere.
   * The two input vectors are relative to geometry_.centerM_. There is no ray
   * bending, reflection, attenuation, or terrain occultation in this model.
   * Regular outward rays use a precomputed integral; near-horizontal, turning,
   * short and out-of-table paths use composite eight-point Gauss integration.
   */
  CORSIKA_HOST_DEVICE inline double sphericalExcessPath(
      SphericalRefractivityView const& table, double ax, double ay, double az, double bx,
      double by, double bz);

} // namespace corsika::radio

#include <corsika/detail/modules/radio/propagators/SphericalRefractivity.inl>
