/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#include "../common/AtmosphereTestSupport.hpp"
#include <catch2/catch_all.hpp>
#include <cmath>

using namespace corsika;
using Catch::Approx;

TEST_CASE("Layered Gladstone-Dale uses the complete atmosphere at its reference point",
          "[atmosphere][gladstone-dale]") {
  auto const root = get_root_CoordinateSystem();
  auto const frame = make_translation(root, {1_km, -2_km, 3_km});
  Point const center(frame, 0_m, 0_m, 0_m);
  Environment<IMediumModel> densityEnvironment;
  create_5layer_atmosphere<IMediumModel>(densityEnvironment, AtmosphereId::USStdBK,
                                         center);
  for (double const referenceHeight : {0., 15000.}) {
    CAPTURE(referenceHeight);
    auto const reference = atmosphere_test::point(frame, referenceHeight);
    auto const referenceDensity = densityEnvironment.getUniverse()
                                      ->getContainingNode(reference)
                                      ->getModelProperties()
                                      .getMassDensity(reference);
    atmosphere_test::environment_type environment;
    create_5layer_atmosphere<atmosphere_test::interface_type, atmosphere_test::extras>(
        environment, AtmosphereId::USStdBK, center, 1.000327, referenceDensity,
        Medium::AirDry1Atm, MagneticFieldVector(frame, 0_T, 0_T, 0_T));
    auto const& referenceModel =
        environment.getUniverse()->getContainingNode(reference)->getModelProperties();
    auto const rho0 = referenceModel.getMassDensity(reference);
    CHECK(referenceModel.getRefractiveIndex(reference) == 1.000327);
    for (double h : {0., 5000., 15000., 50000., 105000.}) {
      auto const p = atmosphere_test::point(frame, h);
      auto const& model =
          environment.getUniverse()->getContainingNode(p)->getModelProperties();
      CHECK(model.getRefractiveIndex(p) - 1. ==
            Approx((1.000327 - 1.) * model.getMassDensity(p) / rho0).margin(3.e-16));
      auto const* exporter = dynamic_cast<IRefractivityModelExport const*>(&model);
      REQUIRE(exporter != nullptr);
      CHECK(exporter->exportRefractivity().inverseReferenceDensity_ == 1. / rho0);
      if (referenceHeight == 0. && h == 15000.) {
        CHECK(model.getRefractiveIndex(p) - 1. == Approx(5.1141e-5).epsilon(2.e-5));
      }
      if (referenceHeight == 0. && h == 105000.) {
        CHECK(model.getRefractiveIndex(p) - 1. < 1.e-9);
      }
    }
  }
}
