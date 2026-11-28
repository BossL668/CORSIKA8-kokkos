/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#include <corsika/media/RefractiveIndexTable.hpp>
#include <catch2/catch_all.hpp>
#include <fstream>
#include <limits>

using namespace corsika;
using Catch::Approx;

TEST_CASE("Independent C8 table uses n-1, log interpolation and inclusive endpoints",
          "[media][refractivity]") {
  RefractiveIndexTable table(std::filesystem::path(REFDATADIR) /
                             "refractivity_reference/independent.dat");
  REQUIRE(table.getIndices().size() == 113001);
  CHECK(table.getRefractiveIndex(0.) == Approx(1.00032).margin(2.e-16).epsilon(0.));
  CHECK(table.getRefractiveIndex(1.) == Approx(1.00030).margin(2.e-16).epsilon(0.));
  CHECK(table.getRefractiveIndex(1.25) == Approx(1.0003025).margin(2.e-16).epsilon(0.));
  double const expected = 1. + std::sqrt(.00028 * .00019);
  CHECK(table.getRefractiveIndex(3000.) == Approx(expected).margin(2.e-16).epsilon(0.));
  CHECK(table.getRefractiveIndex(113000.) ==
        Approx(1.00000000001).margin(2.e-16).epsilon(0.));
  CHECK_THROWS_AS(table.getRefractiveIndex(-1.), std::out_of_range);
  CHECK_THROWS_AS(table.getRefractiveIndex(113000.1), std::out_of_range);
  CHECK_THROWS_AS(table.getRefractiveIndex(std::numeric_limits<double>::quiet_NaN()),
                  std::out_of_range);
}

TEST_CASE("Malformed refractivity tables fail before model construction",
          "[media][refractivity]") {
  auto const path = std::filesystem::current_path() / "invalid-refractivity-test.dat";
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::filesystem::remove(path); }
  } cleanup{path};
  for (std::string const text :
       {"0 1 1 1.0003\n1 1 1 1.0002\n", // n supplied instead of n-1
        "0 1 1 0\n1 1 1 .0002\n", "0 1 1 -.1\n1 1 1 .0002\n",
        "0 1 1 .0003\n0 1 1 .0002\n", "1 1 1 .0003\n2 1 1 .0002\n", "0 1 1 .0003\n",
        "0 1 1 .0003 extra\n1 1 1 .0002\n", "0 1 1 nan\n1 1 1 .0002\n",
        "0 1 .0003\n1 1 .0002\n"}) {
    CAPTURE(text);
    {
      std::ofstream file(path);
      file << text;
    }
    CHECK_THROWS_AS(RefractiveIndexTable(path), std::invalid_argument);
  }
}
