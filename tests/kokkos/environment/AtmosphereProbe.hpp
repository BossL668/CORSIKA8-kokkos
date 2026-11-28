/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#pragma once

#include <corsika/kokkos/environment/EnvironmentDataView.hpp>
#include <vector>

namespace atmosphere_device_test {
  struct Query {
    double positionM[3]{};
    double lengthM{.0001};
  };
  struct Result {
    double densityKgM3{};
    double refractiveIndex{};
    double managedRefractiveIndex{};
    double grammageGcm2{};
    double recoveredLengthM{};
    double boundaryM{};
    int statuses[4]{};
  };
  char const* execution_name();
  std::vector<Result> probe(corsika::kokkos::EnvironmentDataView data,
                            std::vector<Query> const& queries);
} // namespace atmosphere_device_test
