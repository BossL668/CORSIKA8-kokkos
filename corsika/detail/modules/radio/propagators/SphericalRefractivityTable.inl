/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

namespace corsika::radio {
  inline SphericalRefractivityTable::SphericalRefractivityTable(
      std::vector<double> refractivity, double minimumHeightM, double heightStepM,
      double radiusM, std::array<double, 3> centerM,
      RefractivityInterpolation interpolation, std::size_t integralStride,
      std::size_t cosineCount)
      : refractivity_(std::move(refractivity)) {
    if (refractivity_.size() < 11 || !std::isfinite(minimumHeightM) ||
        !std::isfinite(heightStepM) || heightStepM <= 0. || !std::isfinite(radiusM) ||
        radiusM <= 0. || minimumHeightM + radiusM <= 0. || !integralStride ||
        integralStride >= refractivity_.size() || cosineCount < 4 ||
        (interpolation != RefractivityInterpolation::Nearest &&
         interpolation != RefractivityInterpolation::Linear))
      throw std::invalid_argument("invalid spherical refractivity grid");
    for (double n : refractivity_)
      if (!std::isfinite(n) || n < 0.)
        throw std::invalid_argument(
            "spherical refractivity must be finite and nonnegative");
    auto& g = geometry_;
    for (unsigned i = 0; i < 3; ++i) {
      if (!std::isfinite(centerM[i]))
        throw std::invalid_argument("nonfinite spherical atmosphere center");
      g.centerM_[i] = centerM[i];
    }
    g.radiusM_ = radiusM;
    g.minimumHeightM_ = minimumHeightM;
    g.heightStepM_ = heightStepM;
    g.integralStepM_ = integralStride * heightStepM;
    g.heightCount_ = refractivity_.size();
    g.integralHeightCount_ = (g.heightCount_ - 1) / integralStride + 1;
    g.cosineCount_ = cosineCount;
    g.interpolation_ = interpolation;
    if (g.integralHeightCount_ > integrals_.max_size() / cosineCount)
      throw std::length_error("spherical refractivity integral grid is too large");
    integrals_.resize(cosineCount * g.integralHeightCount_);
    double const r0 = radiusM + minimumHeightM;
    for (std::size_t row = 0; row < cosineCount; ++row) {
      double const mu =
          g.minimumCosine_ + (1. - g.minimumCosine_) * row / (cosineCount - 1);
      double const w02 = r0 * r0 * mu * mu;
      double sum = 0.;
      for (std::size_t i = 1; i <= (g.integralHeightCount_ - 1) * integralStride; ++i) {
        double const h0 = (i - 1) * heightStepM, h1 = i * heightStepM;
        double const hm = 0.5 * (h0 + h1);
        double const w0 = std::sqrt(w02 + h0 * (2. * r0 + h0));
        double const wm = std::sqrt(w02 + hm * (2. * r0 + hm));
        double const w1 = std::sqrt(w02 + h1 * (2. * r0 + h1));
        double const n0 = refractivity_[i - 1], n1 = refractivity_[i];
        if (interpolation == RefractivityInterpolation::Nearest) {
          // Exact shell lengths for the two nearest-neighbour half-cells.
          sum += n0 * (hm - h0) * (2. * r0 + hm + h0) / (wm + w0) +
                 n1 * (h1 - hm) * (2. * r0 + h1 + hm) / (w1 + wm);
        } else {
          // Simpson integration of linearly interpolated n-1 times ds/dh.
          sum += heightStepM / 6. *
                 (n0 * (r0 + h0) / w0 + 2. * (n0 + n1) * (r0 + hm) / wm +
                  n1 * (r0 + h1) / w1);
        }
        if (i % integralStride == 0)
          integrals_[row * g.integralHeightCount_ + i / integralStride] = sum;
      }
    }
  }

  template <typename TEnvironment>
  SphericalRefractivityTable makeSphericalRefractivityTable(
      TEnvironment const& environment, Point const& upperLimit, Point const& lowerLimit,
      LengthType step, Point const& center, LengthType radius,
      RefractivityInterpolation interpolation) {
    if (!(step > 0_m) || !std::isfinite(step / 1_m))
      throw std::invalid_argument(
          "spherical refractivity requires a positive height step");
    auto const minimumHeight = (lowerLimit - center).getNorm() - radius - 1_km;
    auto const maximumHeight = (upperLimit - center).getNorm() - radius;
    double const count = (maximumHeight - minimumHeight) / step;
    if (!std::isfinite(count) || count < 10. || count > 1.e7)
      throw std::invalid_argument("invalid spherical refractivity height limits");
    auto const n = static_cast<std::size_t>(count) + 1;
    auto const coordinates = environment.getCoordinateSystem();
    auto const c = center.getCoordinates(coordinates);
    auto const* universe = environment.getUniverse().get();
    std::vector<double> refractivity;
    refractivity.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      Point const point(coordinates, c.getX(), c.getY(),
                        c.getZ() + radius + minimumHeight + i * step);
      auto const* node = universe->getContainingNode(point);
      if (!node || !node->hasModelProperties())
        throw std::invalid_argument(
            "spherical refractivity column leaves the environment");
      refractivity.push_back(node->getModelProperties().getRefractiveIndex(point) - 1.);
    }
    auto const stride =
        std::min(n - 1, std::max(std::size_t{1}, static_cast<std::size_t>(20_m / step)));
    return {std::move(refractivity),
            minimumHeight / 1_m,
            step / 1_m,
            radius / 1_m,
            {c.getX() / 1_m, c.getY() / 1_m, c.getZ() / 1_m},
            interpolation,
            stride};
  }
} // namespace corsika::radio
