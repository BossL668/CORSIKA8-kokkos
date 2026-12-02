/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#include <corsika/kokkos/radio/AntennaLayout.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace corsika::kokkos::radio {
  namespace {
    constexpr double pi = 3.141592653589793238462643383279502884;

    struct Vector3 {
      double x_{};
      double y_{};
      double z_{};
    };

    Vector3 operator+(Vector3 const lhs, Vector3 const rhs) noexcept {
      return {lhs.x_ + rhs.x_, lhs.y_ + rhs.y_, lhs.z_ + rhs.z_};
    }

    Vector3 operator*(double const scale, Vector3 const value) noexcept {
      return {scale * value.x_, scale * value.y_, scale * value.z_};
    }

    double dot(Vector3 const lhs, Vector3 const rhs) noexcept {
      return lhs.x_ * rhs.x_ + lhs.y_ * rhs.y_ + lhs.z_ * rhs.z_;
    }

    Vector3 cross(Vector3 const lhs, Vector3 const rhs) noexcept {
      return {lhs.y_ * rhs.z_ - lhs.z_ * rhs.y_, lhs.z_ * rhs.x_ - lhs.x_ * rhs.z_,
              lhs.x_ * rhs.y_ - lhs.y_ * rhs.x_};
    }

    double norm(Vector3 const value) noexcept { return std::sqrt(dot(value, value)); }

    Vector3 normalized(Vector3 const value, char const* label) {
      double const length = norm(value);
      if (!(length > 0.)) {
        throw std::invalid_argument(std::string("antenna layout requires a non-zero ") +
                                    label);
      }
      return (1. / length) * value;
    }

    std::vector<double> linearSpacing(double first, double last, std::size_t count) {
      std::vector<double> values;
      values.reserve(count);
      if (count == 0) return values;
      if (count == 1) {
        values.push_back(first);
        return values;
      }
      for (std::size_t index = 0; index < count; ++index) {
        double const fraction =
            static_cast<double>(index) / static_cast<double>(count - 1);
        values.push_back(first + fraction * (last - first));
      }
      return values;
    }

    std::vector<double> geometricSpacing(double first, double last, std::size_t count) {
      if (!(first > 0.) || !(last >= first)) {
        throw std::invalid_argument(
            "antenna layout geometric spacing requires 0 < first <= last");
      }
      std::vector<double> values;
      values.reserve(count);
      if (count == 0) return values;
      if (count == 1) {
        values.push_back(last);
        return values;
      }
      double const logFirst = std::log(first);
      double const logLast = std::log(last);
      for (std::size_t index = 0; index < count; ++index) {
        double const fraction =
            static_cast<double>(index) / static_cast<double>(count - 1);
        values.push_back(std::exp(logFirst + fraction * (logLast - logFirst)));
      }
      return values;
    }

    std::vector<double> azimuths(double const stepDeg) {
      if (!(stepDeg > 0.) || !(stepDeg <= 360.)) {
        throw std::invalid_argument(
            "antenna layout azimuth step must be in the interval (0, 360] degrees");
      }
      std::vector<double> values;
      double const step = stepDeg * pi / 180.;
      for (double value = 0.; value < 2. * pi - 1.e-12; value += step) {
        values.push_back(value);
      }
      return values;
    }

    struct Projection {
      Vector3 v_;
      Vector3 vxB_;
      Vector3 vxVxB_;

      Vector3 toGround(double const first, double const second) const {
        double const vertical = v_.z_;
        if (std::abs(vertical) < 1.e-12) {
          throw std::invalid_argument(
              "antenna layout cannot project a horizontal shower to the ground plane");
        }
        // The input point is first*s(vxB) + second*s(vx(vxB)) + third*v.
        // Choose third so that the resulting local vertical coordinate is zero.
        double const third = -(vxB_.z_ * first + vxVxB_.z_ * second) / vertical;
        Vector3 const result = first * vxB_ + second * vxVxB_ + third * v_;
        return {result.x_, result.y_, std::abs(result.z_) < 1.e-10 ? 0. : result.z_};
      }
    };

    Projection makeProjection(AntennaLayoutConfig const& config) {
      if (!std::isfinite(config.zenithRad_) || config.zenithRad_ < 0. ||
          config.zenithRad_ > pi / 2.) {
        throw std::invalid_argument("antenna layout zenith must be in [0, pi/2]");
      }
      if (!std::isfinite(config.azimuthRad_)) {
        throw std::invalid_argument("antenna layout azimuth must be finite");
      }
      Vector3 const v{std::sin(config.zenithRad_) * std::cos(config.azimuthRad_),
                      std::sin(config.zenithRad_) * std::sin(config.azimuthRad_),
                      -std::cos(config.zenithRad_)};
      Vector3 const vNormalized = normalized(v, "shower direction");
      Vector3 const magneticField{config.magneticField_[0], config.magneticField_[1],
                                  config.magneticField_[2]};
      Vector3 const bNormalized = normalized(magneticField, "magnetic field");
      Vector3 const vxB = normalized(cross(vNormalized, bNormalized), "v x B");
      Vector3 const vxVxB = normalized(cross(vNormalized, vxB), "v x (v x B)");
      return {vNormalized, vxB, vxVxB};
    }

    void appendRadialSet(std::vector<AntennaPosition>& output,
                         Projection const& projection, std::vector<double> const& radii,
                         std::vector<double> const& armAzimuths,
                         double const groundHeightM) {
      output.reserve(output.size() + radii.size() * armAzimuths.size());
      for (double const radius : radii) {
        for (double const armAzimuth : armAzimuths) {
          double const first = radius * std::cos(armAzimuth);
          double const second = radius * std::sin(armAzimuth);
          Vector3 const ground = projection.toGround(first, second);
          output.push_back({ground.x_, ground.y_, groundHeightM});
        }
      }
    }
  } // namespace

  AntennaPattern parseAntennaPattern(std::string_view const name) {
    if (name == "starship" || name == "star") return AntennaPattern::Starship;
    if (name == "dense") return AntennaPattern::Dense;
    if (name == "adaptive" || name == "cherenkov") return AntennaPattern::Adaptive;
    if (name == "one-arm" || name == "one_arm") return AntennaPattern::OneArm;
    if (name == "21cma-test161") return AntennaPattern::Cma21Test161;
    if (name == "21cma-ring169") return AntennaPattern::Cma21Ring169;
    if (name == "none") return AntennaPattern::None;
    throw std::invalid_argument("unknown antenna pattern: " + std::string(name));
  }

  std::string_view antennaPatternName(AntennaPattern const pattern) noexcept {
    switch (pattern) {
      case AntennaPattern::Starship:
        return "starship";
      case AntennaPattern::Dense:
        return "dense";
      case AntennaPattern::Adaptive:
        return "adaptive";
      case AntennaPattern::OneArm:
        return "one-arm";
      case AntennaPattern::Cma21Test161:
        return "21cma-test161";
      case AntennaPattern::Cma21Ring169:
        return "21cma-ring169";
      case AntennaPattern::None:
        return "none";
    }
    return "none";
  }

  double cherenkovRadius(double const zenithRad) noexcept {
    return 0.100120823 * std::exp(6.23688357 * zenithRad) + 110.037370;
  }

  double cherenkovRadius21Cma(double const zenithRad, double const primaryEnergyGeV) {
    if (!std::isfinite(zenithRad) || zenithRad < 15. * pi / 180. - 1.e-12 ||
        zenithRad > 75. * pi / 180. + 1.e-12 || !std::isfinite(primaryEnergyGeV) ||
        primaryEnergyGeV < 1.e7 || primaryEnergyGeV > 1.e9) {
      throw std::invalid_argument(
          "21cma-test161 requires zenith in [15, 75] degrees and primary energy "
          "in [1e7, 1e9] GeV");
    }
    // Frozen layout guide, 2026-11-30: resolved Xmax geometry, equal weight per
    // energy/zenith bin. Clipping is a sampling convention near the ground.
    return std::max(0., 3.685845307461181 * std::exp(3.599177991784224 * zenithRad) +
                            14.342220480853626 -
                            19.89970517132409 * std::log10(primaryEnergyGeV / 1.e8));
  }

  double cherenkovRadius21Cma169(double const zenithRad, double const primaryEnergyGeV) {
    if (!std::isfinite(zenithRad) || zenithRad < 30. * pi / 180. - 1.e-12 ||
        zenithRad > 75. * pi / 180. + 1.e-12 || !std::isfinite(primaryEnergyGeV) ||
        primaryEnergyGeV < 1.e7 || primaryEnergyGeV > 1.e10) {
      throw std::invalid_argument(
          "21cma-ring169 requires zenith in [30, 75] degrees and primary energy "
          "in [1e7, 1e10] GeV");
    }
    // Frozen geometrical layout guide, 2026-12-02. The fitted radius is not
    // a frequency-dependent fluence peak or a shower-development selection.
    return std::max(0., 2.2294298161867387 * std::exp(3.962576813858599 * zenithRad) +
                            35.86204176384254 -
                            13.151816571326925 * std::log10(primaryEnergyGeV / 1.e8));
  }

  std::vector<AntennaPosition> makeAntennaLayout(AntennaLayoutConfig const& config) {
    if (config.pattern_ == AntennaPattern::None) return {};
    if (config.pattern_ == AntennaPattern::Cma21Test161) {
      double const radius =
          cherenkovRadius21Cma(config.zenithRad_, config.primaryEnergyGeV_);
      double const lower = std::max(5.5, radius - 60.);
      double const upper = radius + 40.;
      double const denseStep = (upper - lower) / 10.;
      std::vector<double> radii;
      radii.reserve(20);
      if (lower / 6. < denseStep) {
        // Merge a narrow inner region with the dense region. The shared core
        // is the implicit zero endpoint, never another sample on each arm.
        radii = linearSpacing(upper / 16., upper, 16);
      } else {
        radii = linearSpacing(lower / 6., 5. * lower / 6., 5);
        auto const dense = linearSpacing(lower, upper, 11);
        radii.insert(radii.end(), dense.begin(), dense.end());
      }
      double const outerWidth = std::max({60., upper - lower, 0.5 * radius});
      for (double const fraction : {0.1, 0.3, 0.6, 1.}) {
        radii.push_back(upper + fraction * outerWidth);
      }
      auto const projection = makeProjection(config);
      std::vector<AntennaPosition> result{{0., 0., config.groundHeightM_}};
      appendRadialSet(result, projection, radii, azimuths(45.), config.groundHeightM_);
      return result;
    }
    if (config.pattern_ == AntennaPattern::Cma21Ring169) {
      double const radius =
          cherenkovRadius21Cma169(config.zenithRad_, config.primaryEnergyGeV_);
      double const lower = std::max(5.5, radius - std::max(120., 0.5 * radius));
      double const upper = radius + std::max(80., 0.3 * radius);
      double const denseStep = (upper - lower) / 11.;
      std::vector<double> radii;
      radii.reserve(21);
      if (lower / 6. < denseStep) {
        // Keep all five inner and twelve dense samples when their regions
        // merge. The shared core is the only zero-radius observer.
        radii = linearSpacing(upper / 17., upper, 17);
      } else {
        radii = linearSpacing(lower / 6., 5. * lower / 6., 5);
        auto const dense = linearSpacing(lower, upper, 12);
        radii.insert(radii.end(), dense.begin(), dense.end());
      }
      // Preserve the wider 161-point proposal's outer-spacing rule, evaluated
      // with this radius guide, when adding the twelfth dense point. The first
      // outer gap is no smaller than the dense gap and subsequent gaps grow.
      double const narrowLower = std::max(5.5, radius - 60.);
      double const narrowUpper = radius + 40.;
      double const minimumOuterRadius =
          narrowUpper + std::max({60., narrowUpper - narrowLower, 0.5 * radius});
      double const previousDenseStep = (upper - lower) / 10.;
      double const outerStep =
          std::max(lower / 6. < previousDenseStep ? upper / 16. : previousDenseStep,
                   (minimumOuterRadius - upper) / 5.5);
      for (double const fraction : {1., 2.25, 3.75, 5.5}) {
        radii.push_back(upper + fraction * outerStep);
      }
      auto const projection = makeProjection(config);
      std::vector<AntennaPosition> result{{0., 0., config.groundHeightM_}};
      appendRadialSet(result, projection, radii, azimuths(45.), config.groundHeightM_);
      return result;
    }
    if (!(config.maxRadiusM_ > 0.) || !std::isfinite(config.maxRadiusM_)) {
      throw std::invalid_argument(
          "antenna layout maximum radius must be finite and positive");
    }

    Projection const projection = makeProjection(config);
    std::vector<AntennaPosition> result;

    auto const sparseAzimuths = azimuths(config.sparseAzimuthStepDeg_);
    auto const ringAzimuths = azimuths(config.ringAzimuthStepDeg_);
    auto const standardRadii =
        linearSpacing(config.maxRadiusM_ / 30., config.maxRadiusM_, 30);

    switch (config.pattern_) {
      case AntennaPattern::Starship:
        appendRadialSet(result, projection, standardRadii, sparseAzimuths,
                        config.groundHeightM_);
        break;
      case AntennaPattern::Dense:
        appendRadialSet(result, projection, standardRadii, ringAzimuths,
                        config.groundHeightM_);
        break;
      case AntennaPattern::OneArm: {
        if (config.oneArmCount_ == 0 || config.oneArmLengthM_ < 0. ||
            !std::isfinite(config.oneArmLengthM_)) {
          throw std::invalid_argument(
              "one-arm antenna layout requires a finite non-negative length and a "
              "positive count");
        }
        std::vector<double> const radii =
            linearSpacing(-0.5 * config.oneArmLengthM_, 0.5 * config.oneArmLengthM_,
                          config.oneArmCount_);
        appendRadialSet(result, projection, radii, {config.azimuthRad_},
                        config.groundHeightM_);
        break;
      }
      case AntennaPattern::Adaptive: {
        if (config.ringRadialCount_ == 0 || config.innerRadialCount_ == 0 ||
            config.outerRadialCount_ == 0 || config.ringHalfWidthM_ < 0. ||
            !std::isfinite(config.ringHalfWidthM_)) {
          throw std::invalid_argument(
              "adaptive antenna layout requires positive radial counts and a finite "
              "non-negative ring half-width");
        }
        double const ringRadius = cherenkovRadius(config.zenithRad_);
        double const ringLow = std::max(0., ringRadius - config.ringHalfWidthM_);
        double const ringHigh =
            std::min(config.maxRadiusM_, ringRadius + config.ringHalfWidthM_);
        if (!(ringLow < ringHigh)) {
          throw std::invalid_argument(
              "adaptive antenna layout maximum radius does not contain the Cherenkov "
              "ring");
        }

        double const innerStop = std::max(1., ringLow - config.ringHalfWidthM_);
        appendRadialSet(
            result, projection,
            linearSpacing(innerStop / static_cast<double>(config.innerRadialCount_),
                          innerStop, config.innerRadialCount_),
            sparseAzimuths, config.groundHeightM_);
        appendRadialSet(result, projection,
                        linearSpacing(ringLow, ringHigh, config.ringRadialCount_),
                        ringAzimuths, config.groundHeightM_);

        double const outerStart =
            std::min(config.maxRadiusM_, ringHigh + config.ringHalfWidthM_);
        if (outerStart < config.maxRadiusM_) {
          appendRadialSet(
              result, projection,
              geometricSpacing(outerStart, config.maxRadiusM_, config.outerRadialCount_),
              sparseAzimuths, config.groundHeightM_);
        }
        break;
      }
      case AntennaPattern::None:
      case AntennaPattern::Cma21Test161: // Handled before the generic layout controls.
      case AntennaPattern::Cma21Ring169:
        break;
    }
    return result;
  }

} // namespace corsika::kokkos::radio
