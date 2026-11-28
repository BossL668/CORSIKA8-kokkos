/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#include "AtmosphereProbe.hpp"
#include <corsika/kokkos/environment/EnvironmentStorage.hpp>
#include <corsika/kokkos/environment/EnvironmentBorrowedView.hpp>
#include <corsika/kokkos/environment/EnvironmentQuery.hpp>
#include <corsika/kokkos/runtime/Runtime.hpp>

namespace atmosphere_device_test {
  char const* execution_name() { return Kokkos::DefaultExecutionSpace::name(); }

  std::vector<Result> probe(corsika::kokkos::EnvironmentDataView data,
                            std::vector<Query> const& queries) {
    namespace cp = corsika::kokkos;
    static cp::Runtime runtime;
    cp::EnvironmentStorage<Kokkos::DefaultExecutionSpace> storage(data);
    cp::EnvironmentBorrowedView const environment(storage.getDataView());
    auto const managed = storage.getView();
    Kokkos::View<Query*> input("Atmosphere queries", queries.size());
    auto host = Kokkos::create_mirror_view(input);
    for (std::size_t i = 0; i < queries.size(); ++i) host(i) = queries[i];
    Kokkos::deep_copy(input, host);
    Kokkos::View<Result*> output("Atmosphere results", queries.size());
    Kokkos::parallel_for(
        "Atmosphere density and common GD reference", queries.size(), KOKKOS_LAMBDA(int i) {
          auto const& q = input(i);
          auto& r = output(i);
          double const direction[3]{0., 0., 1.};
          auto const location = cp::query_environment(environment, {}, q.positionM);
          r.statuses[0] = static_cast<int>(location.status_);
          if (location.status_ != cp::EnvironmentStatus::Success) return;
          r.densityKgM3 = location.densityGPerCm3_ * 1000.;
          r.refractiveIndex =
              environment.getRefractiveIndex(location.nodeIndex_, q.positionM);
          r.managedRefractiveIndex =
              managed.getRefractiveIndex(location.nodeIndex_, q.positionM);
          auto const grammage = cp::environment_grammage(
              environment, {}, location.nodeIndex_, q.positionM, direction, q.lengthM);
          auto const length =
              cp::environment_arclength(environment, {}, location.nodeIndex_, q.positionM,
                                        direction, grammage.value_);
          auto const boundary = cp::distance_to_environment_boundary(
              environment, {}, q.positionM, direction, location.nodeIndex_);
          r.grammageGcm2 = grammage.value_;
          r.recoveredLengthM = length.value_;
          r.boundaryM = boundary.distanceM_;
          r.statuses[1] = static_cast<int>(grammage.status_);
          r.statuses[2] = static_cast<int>(length.status_);
          r.statuses[3] = static_cast<int>(boundary.status_);
        });
    auto const results = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, output);
    std::vector<Result> out(queries.size());
    for (std::size_t i = 0; i < queries.size(); ++i) out[i] = results(i);
    return out;
  }
} // namespace atmosphere_device_test
