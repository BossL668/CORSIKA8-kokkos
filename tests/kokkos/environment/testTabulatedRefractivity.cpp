/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#include "../../common/AtmosphereTestSupport.hpp"
#include "AtmosphereProbe.hpp"
#include <corsika/media/LinearTabulatedRefractiveIndex.hpp>
#include <corsika/kokkos/environment/EnvironmentSnapshotData.hpp>
#include <corsika/kokkos/environment/EnvironmentSnapshotKey.hpp>
#include <corsika/kokkos/environment/ModelEvaluation.hpp>
#include <corsika/modules/radio/propagators/TabulatedFlatAtmospherePropagator.hpp>
#include <catch2/catch_all.hpp>
#include <cmath>
#include <cstring>

using namespace corsika;
using Catch::Approx;
template <typename T>
using TableMedium =
    LinearTabulatedRefractiveIndex<MediumPropertyModel<UniformMagneticField<T>>>;

TEST_CASE("Independent table survives five-layer assembly and device upload",
          "[kokkos][refractivity]") {
#ifdef ATMOSPHERE_EXPECT_CUDA
  REQUIRE(std::strcmp(atmosphere_device_test::execution_name(), "Cuda") == 0);
#elif defined(ATMOSPHERE_EXPECT_OPENMP)
  REQUIRE(std::strcmp(atmosphere_device_test::execution_name(), "OpenMP") == 0);
#endif
  auto const frame = get_root_CoordinateSystem();
  auto const table = std::make_shared<RefractiveIndexTable const>(
      std::filesystem::path(REFDATADIR) / "refractivity_reference/independent.dat");
  // Translated Earth center checks that the table does not borrow density geometry.
  Point const center(frame, 12_m, -34_m, 56_m);
  atmosphere_test::environment_type environment;
  create_5layer_atmosphere<atmosphere_test::interface_type, TableMedium>(
      environment, AtmosphereId::USStdBK, center, table, center,
      constants::EarthRadius::Mean, Medium::AirDry1Atm,
      MagneticFieldVector(frame, 0_T, 0_T, 0_T));
  kokkos::EnvironmentSnapshot<atmosphere_test::interface_type> snapshot(
      *environment.getUniverse(), frame);
  REQUIRE(snapshot.getModels().size() == 5);
  REQUIRE(snapshot.getRefractiveIndices().size() == table->getIndices().size());
  for (auto const& model : snapshot.getModels()) {
    CHECK(model.refractivityKind_ == kokkos::EnvironmentModel::Refractivity::Tabulated);
    CHECK(model.refractivityTableBegin_ == 0);
    CHECK(model.refractivityTableCount_ == 113001);
  }
  auto data = kokkos::bind_environment_data(snapshot);
  auto const key = kokkos::make_environment_snapshot_key(data);
  auto changed = snapshot.getRefractiveIndices();
  changed[100] += 1.e-6;
  data.refractiveIndices_ = changed.data();
  CHECK(kokkos::make_environment_snapshot_key(data) != key);
  data = kokkos::bind_environment_data(snapshot);
  std::vector<atmosphere_device_test::Query> queries;
  std::vector<double> expected;
  double const atmosphereTop =
      atmosphereParameterList[static_cast<uint8_t>(AtmosphereId::USStdBK)]
          .back()
          .altitude /
      1_m;
  for (int h = 0; h + .25 < atmosphereTop; ++h) {
    atmosphere_device_test::Query query;
    query.positionM[0] = 12.;
    query.positionM[1] = -34.;
    query.positionM[2] = constants::EarthRadius::Mean / 1_m + 56. + h + .25;
    queries.push_back(query);
    Point const point(frame, query.positionM[0] * 1_m, query.positionM[1] * 1_m,
                      query.positionM[2] * 1_m);
    auto const& native =
        environment.getUniverse()->getContainingNode(point)->getModelProperties();
    expected.push_back(native.getRefractiveIndex(point));
    REQUIRE(expected.back() ==
            Approx(table->getRefractiveIndex(h + .25)).margin(3.e-16).epsilon(0.));
  }
  auto const results = atmosphere_device_test::probe(data, queries);
  REQUIRE(results.size() == expected.size());
  for (std::size_t index = 0; index < results.size(); ++index) {
    CAPTURE(index);
    REQUIRE(results[index].statuses[0] == 0);
    REQUIRE(results[index].refractiveIndex ==
            Approx(expected[index]).margin(3.e-16).epsilon(0.));
    REQUIRE(results[index].managedRefractiveIndex ==
            Approx(expected[index]).margin(3.e-16).epsilon(0.));
  }
  // The top layer must keep decreasing n, even though its mass density is constant.
  CHECK(expected[110000] < expected[100000]);
  double const position[3]{12., -34., constants::EarthRadius::Mean / 1_m + 56. + 100.};
  CHECK(std::isnan(kokkos::refractive_index(snapshot.getModels()[0], position)));
}
