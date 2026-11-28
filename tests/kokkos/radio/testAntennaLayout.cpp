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
#include <stdexcept>

namespace {
  using corsika::kokkos::radio::AntennaLayoutConfig;
  using corsika::kokkos::radio::AntennaPattern;
  using corsika::kokkos::radio::antennaPatternName;
  using corsika::kokkos::radio::AntennaPosition;
  using corsika::kokkos::radio::cherenkovRadius;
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
