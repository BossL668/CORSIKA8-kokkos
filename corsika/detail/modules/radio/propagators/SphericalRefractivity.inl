/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

namespace corsika::radio {
  CORSIKA_HOST_DEVICE inline double sphericalRefractivity(
      SphericalRefractivityView const& table, double heightM) {
    auto const& g = table.geometry_;
    double const x = (heightM - g.minimumHeightM_) / g.heightStepM_;
    auto const last = g.heightCount_ - 1;
    double value;
    if (x <= 0.) {
      value = table.refractivity_[0] +
              x * (table.refractivity_[10] - table.refractivity_[0]) / 10.;
    } else if (x >= static_cast<double>(last)) {
      value =
          table.refractivity_[last] +
          (x - last) * (table.refractivity_[last] - table.refractivity_[last - 10]) / 10.;
    } else if (g.interpolation_ == RefractivityInterpolation::Nearest) {
      value = table.refractivity_[static_cast<std::size_t>(x + 0.5)];
    } else {
      auto const i = static_cast<std::size_t>(x);
      double const f = x - i;
      value = (1. - f) * table.refractivity_[i] + f * table.refractivity_[i + 1];
    }
    // Extrapolation may otherwise give n < 1 above the atmosphere.
    return value > 0. ? value : 0.;
  }

  namespace spherical_detail {
    CORSIKA_HOST_DEVICE inline double primitiveAtRow(
        SphericalRefractivityView const& table, std::size_t row, double heightM) {
      auto const& g = table.geometry_;
      double const x = (heightM - g.minimumHeightM_) / g.integralStepM_;
      auto cell = static_cast<std::size_t>(x);
      if (cell >= g.integralHeightCount_ - 1) cell = g.integralHeightCount_ - 2;
      double const f = x - cell;
      double const mu =
          g.minimumCosine_ + (1. - g.minimumCosine_) * row / (g.cosineCount_ - 1);
      double const r0 = g.radiusM_ + g.minimumHeightM_;
      double const dh0 = cell * g.integralStepM_;
      double const dh1 = dh0 + g.integralStepM_;
      double const w0 = ::sqrt(r0 * r0 * mu * mu + dh0 * (2. * r0 + dh0));
      double const w1 = ::sqrt(r0 * r0 * mu * mu + dh1 * (2. * r0 + dh1));
      double const d0 = sphericalRefractivity(table, g.minimumHeightM_ + dh0) *
                        (r0 + dh0) / w0 * g.integralStepM_;
      double const d1 = sphericalRefractivity(table, g.minimumHeightM_ + dh1) *
                        (r0 + dh1) / w1 * g.integralStepM_;
      auto const offset = row * g.integralHeightCount_ + cell;
      // Cubic Hermite interpolation preserves the local optical-path derivative.
      double const f2 = f * f, f3 = f2 * f;
      return (2. * f3 - 3. * f2 + 1.) * table.integrals_[offset] +
             (f3 - 2. * f2 + f) * d0 +
             (-2. * f3 + 3. * f2) * table.integrals_[offset + 1] + (f3 - f2) * d1;
    }

    CORSIKA_HOST_DEVICE inline double primitiveDifference(
        SphericalRefractivityView const& table, double mu, double h0, double h1) {
      auto const& g = table.geometry_;
      double const x =
          (mu - g.minimumCosine_) * (g.cosineCount_ - 1) / (1. - g.minimumCosine_);
      auto i = static_cast<std::size_t>(x);
      if (i > 0) --i;
      if (i > g.cosineCount_ - 4) i = g.cosineCount_ - 4;
      double const f = x - i;
      double const weights[4] = {
          -(f - 1.) * (f - 2.) * (f - 3.) / 6., f * (f - 2.) * (f - 3.) / 2.,
          -f * (f - 1.) * (f - 3.) / 2., f * (f - 1.) * (f - 2.) / 6.};
      double result = 0.;
      for (unsigned j = 0; j < 4; ++j)
        result += weights[j] *
                  (primitiveAtRow(table, i + j, h1) - primitiveAtRow(table, i + j, h0));
      return result;
    }

    CORSIKA_HOST_DEVICE inline double integrate(SphericalRefractivityView const& table,
                                                double ax, double ay, double az,
                                                double dx, double dy, double dz,
                                                double distance) {
      // Independent of track subdivision. Vacuum is added analytically by callers.
      double const nodes[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267,
                               0.9602898564975363};
      double const weights[4] = {0.3626837833783620, 0.3137066458778873,
                                 0.2223810344533745, 0.1012285362903763};
      auto const count =
          static_cast<std::size_t>(::ceil(distance / table.geometry_.fallbackStepM_));
      double const half = 0.5 / count;
      double sum = 0.;
      for (std::size_t i = 0; i < count; ++i) {
        double const middle = (i + 0.5) / count;
        for (unsigned j = 0; j < 4; ++j) {
          for (int sign = -1; sign <= 1; sign += 2) {
            double const t = middle + sign * half * nodes[j];
            double const x = ax + t * dx, y = ay + t * dy, z = az + t * dz;
            double const h = ::sqrt(x * x + y * y + z * z) - table.geometry_.radiusM_;
            sum += weights[j] * sphericalRefractivity(table, h);
          }
        }
      }
      return sum * half * distance;
    }
  } // namespace spherical_detail

  CORSIKA_HOST_DEVICE inline double sphericalExcessPath(
      SphericalRefractivityView const& table, double ax, double ay, double az, double bx,
      double by, double bz) {
    double const dx = bx - ax, dy = by - ay, dz = bz - az;
    double const distance = ::sqrt(dx * dx + dy * dy + dz * dz);
    if (distance == 0.) return 0.;
    auto const& g = table.geometry_;
    double const ra = ::sqrt(ax * ax + ay * ay + az * az);
    double const rb = ::sqrt(bx * bx + by * by + bz * bz);
    double const low = ra < rb ? ra : rb;
    double const high = ra < rb ? rb : ra;
    double const outward =
        (ra < rb ? ax * dx + ay * dy + az * dz : -(bx * dx + by * dy + bz * dz)) /
        distance;
    double const r0 = g.radiusM_ + g.minimumHeightM_;
    // Stable r0^2 - impact_parameter^2, avoiding subtraction of Earth radii squared.
    double const w2 = outward * outward - (low - r0) * (low + r0);
    double const mu2 = w2 / (r0 * r0);
    double const maximumHeight =
        g.minimumHeightM_ + (g.integralHeightCount_ - 1) * g.integralStepM_;
    if (distance >= 100. && outward > 0. && low >= r0 &&
        high - g.radiusM_ <= maximumHeight &&
        mu2 >= g.minimumCosine_ * g.minimumCosine_) {
      double const mu = mu2 < 1. ? ::sqrt(mu2) : 1.;
      return spherical_detail::primitiveDifference(table, mu, low - g.radiusM_,
                                                   high - g.radiusM_);
    }
    return spherical_detail::integrate(table, ax, ay, az, dx, dy, dz, distance);
  }
} // namespace corsika::radio
