/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once
#include <corsika/kokkos/radio/RadioConfig.hpp>
#include <corsika/kokkos/radio/RadioWaveforms.hpp>
#include <corsika/kokkos/em/LeptonTransportRecord.hpp>
#include <array>
#include <vector>

namespace spherical_radio_test {
  struct Query {
    double source_[3];
    double destination_[3];
    double timeS_;
    double sourceIndex_;
    double destinationIndex_;
    double independentlyIntegratedTimeS_;
  };
  struct Fixture {
    corsika::kokkos::radio::RadioConfig config_;
    std::vector<corsika::kokkos::LeptonTransportRecord> tracks_;
    corsika::kokkos::radio::RadioWaveforms expected_;
    std::vector<Query> queries_;
  };
  Fixture makeFixture(bool independentTable,
                      corsika::radio::RefractivityInterpolation interpolation);
} // namespace spherical_radio_test
