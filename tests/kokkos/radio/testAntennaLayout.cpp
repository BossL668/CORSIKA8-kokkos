/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#include <corsika/kokkos/radio/AntennaLayout.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace {
  using corsika::kokkos::radio::AntennaLayoutConfig;
  using corsika::kokkos::radio::AntennaPattern;
  using corsika::kokkos::radio::antennaPatternName;
  using corsika::kokkos::radio::AntennaPosition;
  using corsika::kokkos::radio::cherenkovRadius;
  using corsika::kokkos::radio::cherenkovRadius21Cma;
  using corsika::kokkos::radio::cherenkovRadius21Cma169;
  using corsika::kokkos::radio::makeAntennaLayout;
  using corsika::kokkos::radio::parseAntennaPattern;

  AntennaLayoutConfig makeConfig(AntennaPattern pattern) {
    AntennaLayoutConfig config;
    config.pattern_ = pattern;
    config.zenithRad_ = 60. * 3.14159265358979323846 / 180.;
    config.azimuthRad_ = 270. * 3.14159265358979323846 / 180.;
    config.magneticField_ = {1., 0., 0.};
    config.groundHeightM_ = 2650.;
    return config;
  }
} // namespace

TEST_CASE("Antenna layout pattern aliases and counts", "[kokkos][radio][antenna]") {
  REQUIRE(parseAntennaPattern("starship") == AntennaPattern::Starship);
  REQUIRE(parseAntennaPattern("star") == AntennaPattern::Starship);
  REQUIRE(parseAntennaPattern("dense") == AntennaPattern::Dense);
  REQUIRE(parseAntennaPattern("adaptive") == AntennaPattern::Adaptive);
  REQUIRE(parseAntennaPattern("cherenkov") == AntennaPattern::Adaptive);
  REQUIRE(parseAntennaPattern("one-arm") == AntennaPattern::OneArm);
  REQUIRE(antennaPatternName(AntennaPattern::Starship) == "starship");

  REQUIRE(makeAntennaLayout(makeConfig(AntennaPattern::Starship)).size() == 240);
  REQUIRE(makeAntennaLayout(makeConfig(AntennaPattern::Dense)).size() == 720);
  REQUIRE(makeAntennaLayout(makeConfig(AntennaPattern::Adaptive)).size() == 376);
  REQUIRE(makeAntennaLayout(makeConfig(AntennaPattern::OneArm)).size() == 150);
}

TEST_CASE("Antenna layout is projected to the requested ground height",
          "[kokkos][radio][antenna]") {
  auto config = makeConfig(AntennaPattern::Adaptive);
  auto const positions = makeAntennaLayout(config);
  REQUIRE_FALSE(positions.empty());
  for (auto const& position : positions) {
    REQUIRE(position.upM_ == Catch::Approx(config.groundHeightM_));
    REQUIRE(std::isfinite(position.northM_));
    REQUIRE(std::isfinite(position.westM_));
  }
  REQUIRE(cherenkovRadius(config.zenithRad_) == Catch::Approx(178.7457801));
}

TEST_CASE("Standard radial sampling matches the simulationtool pattern",
          "[kokkos][radio][antenna]") {
  auto config = makeConfig(AntennaPattern::Starship);
  config.zenithRad_ = 0.;
  config.azimuthRad_ = 0.;
  auto const positions = makeAntennaLayout(config);
  REQUIRE(positions.size() == 240);

  auto const radius = [](AntennaPosition const& position) {
    return std::hypot(position.northM_, position.westM_);
  };
  REQUIRE(radius(positions.front()) == Catch::Approx(config.maxRadiusM_ / 30.));
  REQUIRE(radius(positions[29 * 8]) == Catch::Approx(config.maxRadiusM_));
}

TEST_CASE("Antenna layout rejects a degenerate magnetic basis",
          "[kokkos][radio][antenna]") {
  auto config = makeConfig(AntennaPattern::Starship);
  config.magneticField_ = {0., 0., 0.};
  REQUIRE_THROWS_AS(makeAntennaLayout(config), std::invalid_argument);
}

TEST_CASE("21CMA test layout has one core and twenty distinct radii on eight arms",
          "[kokkos][radio][antenna]") {
  REQUIRE(parseAntennaPattern("21cma-test161") == AntennaPattern::Cma21Test161);
  REQUIRE(antennaPatternName(AntennaPattern::Cma21Test161) == "21cma-test161");
  for (double const energy : {1.e7, 1.e8, 1.e9}) {
    for (double const theta :
         {15., 41.079914699013, 57.203166312550, 66.406792014674, 75.}) {
      for (double const phi : {0., 90., 180.}) {
        auto config = makeConfig(AntennaPattern::Cma21Test161);
        config.primaryEnergyGeV_ = energy;
        config.zenithRad_ = theta * std::acos(-1.) / 180.;
        config.azimuthRad_ = phi * std::acos(-1.) / 180.;
        auto const positions = makeAntennaLayout(config);
        REQUIRE(positions.size() == 161);
        REQUIRE(positions.front().northM_ == 0.);
        REQUIRE(positions.front().westM_ == 0.);
        std::set<std::pair<double, double>> unique;
        double previousRadius = 0.;
        for (std::size_t i = 0; i < positions.size(); ++i) {
          auto const& point = positions[i];
          REQUIRE(point.upM_ == config.groundHeightM_);
          unique.emplace(point.northM_, point.westM_);
          // Orthogonal projection back to the shower plane recovers r even
          // though the tilted ground footprint is elliptical.
          double const along = std::sin(config.zenithRad_) *
                               (point.northM_ * std::cos(config.azimuthRad_) +
                                point.westM_ * std::sin(config.azimuthRad_));
          double const radius = std::sqrt(point.northM_ * point.northM_ +
                                          point.westM_ * point.westM_ - along * along);
          if (i > 0 && (i - 1) % 8 == 0) {
            REQUIRE(radius > previousRadius);
            previousRadius = radius;
          } else if (i > 0) {
            REQUIRE(radius == Catch::Approx(previousRadius).margin(1.e-9));
          }
        }
        REQUIRE(unique.size() == 161);
        // Generic arm/radius options must not change this fixed site layout.
        config.maxRadiusM_ = 1.;
        config.sparseAzimuthStepDeg_ = 10.;
        auto const fixed = makeAntennaLayout(config);
        for (std::size_t i = 0; i < fixed.size(); ++i) {
          REQUIRE(fixed[i].northM_ == positions[i].northM_);
          REQUIRE(fixed[i].westM_ == positions[i].westM_);
        }
      }
    }
  }
}

TEST_CASE("21CMA layout merges an overly dense inner region",
          "[kokkos][radio][antenna]") {
  auto config = makeConfig(AntennaPattern::Cma21Test161);
  config.primaryEnergyGeV_ = 1.e8;
  for (double const theta : {15., 41., 57., 66., 75.}) {
    config.zenithRad_ = theta * std::acos(-1.) / 180.;
    double const radius = cherenkovRadius21Cma(config.zenithRad_, 1.e8);
    auto const positions = makeAntennaLayout(config);
    std::array<double, 20> radii{};
    for (std::size_t i = 0; i < radii.size(); ++i) {
      auto const& point = positions[1 + 8 * i];
      double const along =
          std::sin(config.zenithRad_) * (point.northM_ * std::cos(config.azimuthRad_) +
                                         point.westM_ * std::sin(config.azimuthRad_));
      radii[i] = std::sqrt(point.northM_ * point.northM_ + point.westM_ * point.westM_ -
                           along * along);
    }
    REQUIRE(radii[15] == Catch::Approx(radius + 40.));
    if (radius < 120.) {
      for (std::size_t i = 1; i < 16; ++i) {
        REQUIRE(radii[i] - radii[i - 1] == Catch::Approx(radii[0]));
      }
    } else {
      REQUIRE(radii[0] >= radii[6] - radii[5] - 1.e-9);
      REQUIRE(radii[6] - radii[5] == Catch::Approx(10.));
    }
    double const firstGap = radii[16] - radii[15];
    for (std::size_t i = 17; i < 20; ++i) {
      REQUIRE(radii[i] - radii[i - 1] == Catch::Approx((i - 15) * firstGap));
    }
  }
}

TEST_CASE("21CMA radius has an energy trend and rejects unsupported inputs",
          "[kokkos][radio][antenna]") {
  double const theta = std::acos(-1.) / 3.;
  REQUIRE(cherenkovRadius21Cma(theta, 1.e7) > cherenkovRadius21Cma(theta, 1.e8));
  REQUIRE(cherenkovRadius21Cma(theta, 1.e8) > cherenkovRadius21Cma(theta, 1.e9));
  REQUIRE_THROWS_AS(cherenkovRadius21Cma(0., 1.e8), std::invalid_argument);
  REQUIRE_THROWS_AS(cherenkovRadius21Cma(theta, 0.), std::invalid_argument);
  REQUIRE_THROWS_AS(cherenkovRadius21Cma(theta, 1.e10), std::invalid_argument);
  REQUIRE_THROWS_AS(cherenkovRadius21Cma(theta, std::numeric_limits<double>::quiet_NaN()),
                    std::invalid_argument);
}

TEST_CASE("21CMA ring169 keeps a unique core and twenty-one radii on eight arms",
          "[kokkos][radio][antenna]") {
  REQUIRE(parseAntennaPattern("21cma-ring169") == AntennaPattern::Cma21Ring169);
  REQUIRE(antennaPatternName(AntennaPattern::Cma21Ring169) == "21cma-ring169");
  for (int energyBin = 0; energyBin <= 15; ++energyBin) {
    for (double const theta :
         {30., 41.079914699013, 57.203166312550, 66.406792014674, 75.}) {
      for (double const phi : {0., 90., 180., 315.}) {
        auto config = makeConfig(AntennaPattern::Cma21Ring169);
        config.primaryEnergyGeV_ = std::pow(10., 7. + 0.2 * energyBin);
        config.zenithRad_ = theta * std::acos(-1.) / 180.;
        config.azimuthRad_ = phi * std::acos(-1.) / 180.;
        auto const positions = makeAntennaLayout(config);
        REQUIRE(positions.size() == 169);
        REQUIRE(positions.front().northM_ == 0.);
        REQUIRE(positions.front().westM_ == 0.);
        std::set<std::pair<double, double>> unique;
        double previousRadius = 0.;
        for (std::size_t i = 0; i < positions.size(); ++i) {
          auto const& point = positions[i];
          REQUIRE(point.upM_ == config.groundHeightM_);
          REQUIRE(std::isfinite(point.northM_));
          REQUIRE(std::isfinite(point.westM_));
          unique.emplace(point.northM_, point.westM_);
          double const along = std::sin(config.zenithRad_) *
                               (point.northM_ * std::cos(config.azimuthRad_) +
                                point.westM_ * std::sin(config.azimuthRad_));
          double const radius = std::sqrt(point.northM_ * point.northM_ +
                                          point.westM_ * point.westM_ - along * along);
          if (i > 0 && (i - 1) % 8 == 0) {
            REQUIRE(radius > previousRadius);
            previousRadius = radius;
          } else if (i > 0) {
            REQUIRE(radius == Catch::Approx(previousRadius).margin(1.e-8));
          }
        }
        REQUIRE(unique.size() == 169);
        // The fixed layout must not inherit unrelated generic layout controls.
        config.maxRadiusM_ = 1.;
        config.ringRadialCount_ = 3;
        config.sparseAzimuthStepDeg_ = 10.;
        auto const fixed = makeAntennaLayout(config);
        REQUIRE(fixed.size() == positions.size());
        for (std::size_t i = 0; i < positions.size(); ++i) {
          REQUIRE(fixed[i].northM_ == positions[i].northM_);
          REQUIRE(fixed[i].westM_ == positions[i].westM_);
        }
      }
    }
  }
}

TEST_CASE("21CMA ring169 preserves inner sampling and progressively sparse outer gaps",
          "[kokkos][radio][antenna]") {
  bool sawMerged = false;
  bool sawSeparate = false;
  for (double const energy : {1.e7, 1.e8, 1.e9, 1.e10}) {
    for (int theta = 30; theta <= 75; ++theta) {
      auto config = makeConfig(AntennaPattern::Cma21Ring169);
      config.primaryEnergyGeV_ = energy;
      config.zenithRad_ = theta * std::acos(-1.) / 180.;
      double const radius = cherenkovRadius21Cma169(config.zenithRad_, energy);
      double const lower = std::max(5.5, radius - std::max(120., 0.5 * radius));
      double const upper = radius + std::max(80., 0.3 * radius);
      auto const positions = makeAntennaLayout(config);
      std::array<double, 22> radii{}; // Include the core as the implicit zero endpoint.
      for (std::size_t i = 1; i < radii.size(); ++i) {
        auto const& point = positions[1 + 8 * (i - 1)];
        double const along =
            std::sin(config.zenithRad_) * (point.northM_ * std::cos(config.azimuthRad_) +
                                           point.westM_ * std::sin(config.azimuthRad_));
        radii[i] = std::sqrt(point.northM_ * point.northM_ + point.westM_ * point.westM_ -
                             along * along);
      }
      double denseStep = (upper - lower) / 11.;
      REQUIRE(radii[17] == Catch::Approx(upper));
      if (lower / 6. < denseStep) {
        sawMerged = true;
        denseStep = upper / 17.;
        for (std::size_t i = 1; i <= 17; ++i) {
          REQUIRE(radii[i] - radii[i - 1] == Catch::Approx(denseStep));
        }
      } else {
        sawSeparate = true;
        for (std::size_t i = 1; i <= 6; ++i) {
          REQUIRE(radii[i] - radii[i - 1] == Catch::Approx(lower / 6.));
        }
        for (std::size_t i = 7; i <= 17; ++i) {
          REQUIRE(radii[i] - radii[i - 1] == Catch::Approx(denseStep));
        }
        REQUIRE(radii[1] >= denseStep - 1.e-9);
      }
      double const outerStep = radii[18] - radii[17];
      REQUIRE(outerStep >= denseStep - 1.e-9);
      for (std::size_t i = 19; i <= 21; ++i) {
        REQUIRE(radii[i] - radii[i - 1] ==
                Catch::Approx((1. + 0.25 * (i - 18)) * outerStep));
      }
      double const narrowLower = std::max(5.5, radius - 60.);
      double const narrowUpper = radius + 40.;
      REQUIRE(radii.back() >=
              narrowUpper + std::max({60., narrowUpper - narrowLower, 0.5 * radius}) -
                  1.e-9);
    }
  }
  REQUIRE(sawMerged);
  REQUIRE(sawSeparate);
}

TEST_CASE("21CMA ring169 radius supports the planned energy domain explicitly",
          "[kokkos][radio][antenna]") {
  double const theta = std::acos(-1.) / 3.;
  REQUIRE(cherenkovRadius21Cma169(theta, 1.e7) > cherenkovRadius21Cma169(theta, 1.e8));
  REQUIRE(cherenkovRadius21Cma169(theta, 1.e8) > cherenkovRadius21Cma169(theta, 1.e9));
  REQUIRE(cherenkovRadius21Cma169(theta, 1.e9) > cherenkovRadius21Cma169(theta, 1.e10));
  REQUIRE(std::isfinite(cherenkovRadius21Cma169(30. * std::acos(-1.) / 180., 1.e10)));
  REQUIRE_THROWS_AS(cherenkovRadius21Cma169(29. * std::acos(-1.) / 180., 1.e8),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(cherenkovRadius21Cma169(76. * std::acos(-1.) / 180., 1.e8),
                    std::invalid_argument);
  for (double const energy : {0., 1.e6, 1.e11, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
    REQUIRE_THROWS_AS(cherenkovRadius21Cma169(theta, energy), std::invalid_argument);
  }
  REQUIRE_THROWS_AS(
      cherenkovRadius21Cma169(std::numeric_limits<double>::quiet_NaN(), 1.e8),
      std::invalid_argument);
}
