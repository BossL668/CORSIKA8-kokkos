/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#include <corsika/modules/radio/propagators/SphericalRefractivityTable.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <array>
#include <iostream>
#include <limits>

namespace {
  namespace r = corsika::radio;
  constexpr double earth = 6371000.;
  using V = std::array<double, 3>;
  double excess(r::SphericalRefractivityView const& table, V a, V b) {
    return r::sphericalExcessPath(table, a[0], a[1], a[2], b[0], b[1], b[2]);
  }
  double distance(V a, V b) {
    return std::hypot(std::hypot(a[0] - b[0], a[1] - b[1]), a[2] - b[2]);
  }
  // Independent long-double Simpson oracle, evaluated from an analytic n(h).
  template <typename F>
  double oracle(V a, V b, F refractivity) {
    std::size_t const count = 2 * (static_cast<std::size_t>(distance(a, b) / 10.) + 1);
    long double sum = 0.;
    for (std::size_t i = 0; i <= count; ++i) {
      long double radius2 = 0.;
      for (unsigned j = 0; j < 3; ++j) {
        long double const x = a[j] + static_cast<long double>(i) / count * (b[j] - a[j]);
        radius2 += x * x;
      }
      long double const value = refractivity(std::sqrt(radius2) - earth);
      sum += (i == 0 || i == count ? 1 : i % 2 ? 4 : 2) * value;
    }
    return sum * distance(a, b) / (3 * count);
  }
  std::vector<double> exponential(double step = 1.) {
    std::vector<double> values(static_cast<std::size_t>(120000. / step) + 1);
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = 0.000327 * std::exp(-static_cast<double>(i) * step / 8000.);
    return values;
  }
} // namespace

TEST_CASE("Spherical straight rays agree with an independent radial integral",
          "[radio][curved]") {
  r::SphericalRefractivityTable table(exponential(), 0., 1., earth);
  double maximumErrorNs = 0.;
  for (double altitude : {0., 2650., 5000.}) {
    for (double degrees : {0., 15., 45., 68., 75., 80., 85., 87., 88.5, 89., 90., 92.}) {
      for (double length : {0.1, 50., 100., 1000., 55000., 120000.}) {
        double const theta = degrees * std::acos(-1.) / 180.;
        V const a{0., 0., earth + altitude};
        V const b{length * std::sin(theta), 0., a[2] + length * std::cos(theta)};
        // Do not use the exponential oracle below the sampled lower boundary,
        // where the model deliberately uses C7-like linear extrapolation.
        if (degrees > 90. && altitude == 0.) continue;
        if (degrees > 90. && length > 55000. && altitude == 2650.) continue;
        double const expected =
            oracle(a, b, [](long double h) { return .000327L * std::exp(-h / 8000.L); });
        double const actual = excess(table.view(), a, b);
        double const errorNs = std::abs(actual - expected) / .299792458;
        CAPTURE(altitude, degrees, length, errorNs);
        REQUIRE(std::isfinite(actual));
        REQUIRE(errorNs < .02);
        REQUIRE(excess(table.view(), b, a) == Catch::Approx(actual).margin(2.e-10));
        maximumErrorNs = std::max(maximumErrorNs, errorNs);
      }
    }
  }
  std::cout << "curved exponential maximum delay error [ns]: " << maximumErrorNs << '\n';
}

TEST_CASE("Spherical propagation has correct vacuum and uniform limits",
          "[radio][curved]") {
  for (double value : {0., .000327}) {
    r::SphericalRefractivityTable table(std::vector<double>(12001, value), 0., 10., earth,
                                        {}, r::RefractivityInterpolation::Linear, 2,
                                        1025);
    for (auto const& endpoints : std::vector<std::pair<V, V>>{
             {{0., 0., earth + 2650.}, {100000., 23000., earth + 30000.}},
             {{0., 0., earth + 2650.}, {300000., 0., earth + 2650.}},
             {{-10000., 0., earth + 100.}, {10000., 0., earth + 100.}},
             {{0., 0., earth - 100.}, {1000., 0., earth + 2000.}},
             {{0., 0., earth + 150000.}, {100., 0., earth + 150000.}}}) {
      auto const& [a, b] = endpoints;
      REQUIRE(excess(table.view(), a, b) ==
              Catch::Approx(value * distance(a, b)).margin(3.e-6));
    }
    V const a{0., 0., earth + 2650.};
    REQUIRE(excess(table.view(), a, a) == 0.);
  }
}

TEST_CASE("Spherical table policies, validation and quadrature convergence",
          "[radio][curved]") {
  REQUIRE_THROWS_AS((r::SphericalRefractivityTable({}, 0., 1., earth)),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(
      (r::SphericalRefractivityTable(std::vector<double>(11, -1.), 0., 1., earth, {},
                                     r::RefractivityInterpolation::Linear, 1)),
      std::invalid_argument);
  REQUIRE_THROWS_AS((r::SphericalRefractivityTable(exponential(100.), 0., 0., earth)),
                    std::invalid_argument);
  for (auto mode :
       {r::RefractivityInterpolation::Linear, r::RefractivityInterpolation::Nearest}) {
    auto values = exponential(10.);
    r::SphericalRefractivityTable table(values, 0., 10., earth, {}, mode, 2);
    auto view = table.view();
    REQUIRE(r::sphericalRefractivity(view, 0.) == values.front());
    double const expected = mode == r::RefractivityInterpolation::Linear
                                ? .75 * values[20] + .25 * values[21]
                                : values[20];
    REQUIRE(r::sphericalRefractivity(view, 202.5) == expected);
    REQUIRE(r::sphericalRefractivity(view, 1.e9) == 0.);
    V const a{0., 0., earth + 2650.}, b{200000., 0., earth + 2650.};
    double const coarse = excess(view, a, b);
    view.geometry_.fallbackStepM_ = 100.;
    double const fine = excess(view, a, b);
    REQUIRE(std::abs(coarse - fine) / .299792458 < .02);
  }
}
