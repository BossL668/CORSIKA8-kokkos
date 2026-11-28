/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#include "SphericalRadioFixture.hpp"
#include <corsika/kokkos/radio/RadioAccumulator.hpp>
#include <corsika/kokkos/radio/CooperativeRadioMerge.hpp>
#include <corsika/kokkos/runtime/Runtime.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <iostream>
#include <iomanip>
#include <type_traits>

namespace {
  namespace cr = corsika::kokkos::radio;
  using Execution = Kokkos::DefaultExecutionSpace;
  using Memory = Execution::memory_space;
  using Accumulator = cr::RadioAccumulator<Execution>;
  void runtime() { static corsika::kokkos::Runtime runtime; }
  template <typename T>
  auto upload(std::vector<T> const& input) {
    Kokkos::View<T*, Memory> result("spherical input", input.size());
    auto host = Kokkos::create_mirror_view(result);
    for (std::size_t i = 0; i < input.size(); ++i) host(i) = input[i];
    Kokkos::deep_copy(result, host);
    return result;
  }
} // namespace

TEST_CASE("Spherical paths and waveforms agree with native C8",
          "[kokkos][radio][curved]") {
  runtime();
#ifdef CORSIKA_RADIO_EXPECT_CUDA
  static_assert(std::is_same_v<Execution, Kokkos::Cuda>);
#elif defined(CORSIKA_RADIO_EXPECT_OPENMP)
  static_assert(std::is_same_v<Execution, Kokkos::OpenMP>);
#endif
  std::cout << "spherical radio execution space: " << Execution::name() << '\n';
  for (bool independent : {false, true}) {
    for (auto mode : {corsika::radio::RefractivityInterpolation::Nearest,
                      corsika::radio::RefractivityInterpolation::Linear}) {
      CAPTURE(independent, static_cast<int>(mode));
      auto fixture = spherical_radio_test::makeFixture(independent, mode);
      auto const& c = fixture.config_;
      auto refractivity = upload(c.propagation_.refractivity_);
      auto integrals = upload(c.propagation_.integratedRefractivity_);
      auto transformed = fixture.queries_;
      // Rotate the radial direction away from the z axis, then translate the
      // center. The radial physics must be independent of the coordinate frame.
      if (independent) {
        for (auto& q : transformed) {
          for (double* p : {q.source_, q.destination_}) {
            double const x = p[0], z = p[2];
            p[0] = .6 * x + .8 * z + 1000.;
            p[1] -= 2000.;
            p[2] = -.8 * x + .6 * z + 3000.;
          }
        }
      }
      auto queries = upload(transformed);
      Kokkos::View<double * [3], Memory> results("spherical paths",
                                                 fixture.queries_.size());
      cr::RadioPropagationView view;
      view.spherical_ = c.propagation_.spherical_;
      if (independent) {
        view.spherical_.centerM_[0] = 1000.;
        view.spherical_.centerM_[1] = -2000.;
        view.spherical_.centerM_[2] = 3000.;
      }
      view.refractivity_ = refractivity.data();
      view.integratedRefractivity_ = integrals.data();
      Kokkos::parallel_for(
          "spherical paths", Kokkos::RangePolicy<Execution>(0, fixture.queries_.size()),
          KOKKOS_LAMBDA(std::size_t i) {
            auto const q = queries(i);
            cr::RadioObserverView observer;
            for (unsigned j = 0; j < 3; ++j) observer.positionM_[j] = q.destination_[j];
            auto const path =
                cr::propagate(view, {q.source_[0], q.source_[1], q.source_[2]}, observer);
            results(i, 0) = path.propagationTimeS_;
            results(i, 1) = path.refractiveIndexSource_;
            results(i, 2) = path.refractiveIndexDestination_;
          });
      auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, results);
      double maximumDelayErrorNs = 0.;
      for (std::size_t i = 0; i < fixture.queries_.size(); ++i) {
        CAPTURE(i);
        auto const& expected = fixture.queries_[i];
        INFO(std::setprecision(17)
             << "path time " << host(i, 0) << " native " << expected.timeS_ << " delta "
             << host(i, 0) - expected.timeS_);
        // Rotating coordinates can move a quadrature node across a half-metre
        // nearest-bin boundary. The discrete policy is not continuous there.
        double const tolerance =
            independent && mode == corsika::radio::RefractivityInterpolation::Nearest
                ? 2.e-13
                : 1.e-14;
        REQUIRE(host(i, 0) ==
                Catch::Approx(expected.timeS_).margin(tolerance).epsilon(0.));
        REQUIRE(host(i, 1) ==
                Catch::Approx(expected.sourceIndex_).margin(5.e-15).epsilon(0.));
        REQUIRE(host(i, 2) ==
                Catch::Approx(expected.destinationIndex_).margin(5.e-15).epsilon(0.));
        double const delayErrorNs =
            std::abs(host(i, 0) - expected.independentlyIntegratedTimeS_) * 1.e9;
        CAPTURE(delayErrorNs);
        REQUIRE(delayErrorNs < .02);
        maximumDelayErrorNs = std::max(maximumDelayErrorNs, delayErrorNs);
      }
      std::cout << "native-profile integral maximum delay error [ns], independent="
                << independent << ", interpolation=" << static_cast<int>(mode) << ": "
                << maximumDelayErrorNs << '\n';
      for (bool deterministic : {false, true}) {
        CAPTURE(deterministic);
        auto config = c;
        config.deterministic_ = deterministic;
        Accumulator accumulator;
        accumulator.initialize(config);
        auto records = upload(fixture.tracks_);
        accumulator.accumulateLeptonTracks(records, fixture.tracks_.size());
        auto waveforms = accumulator.download();
        REQUIRE(accumulator.statistics().fixedPointOverflows_ == 0);
        REQUIRE(accumulator.statistics().coreasContributions_ > 0);
        REQUIRE(accumulator.statistics().zhsContributions_ > 0);
        for (unsigned algorithm = 0; algorithm < 2; ++algorithm) {
          auto const& actual = algorithm ? waveforms.zhs_ : waveforms.coreas_;
          auto const& expected =
              algorithm ? fixture.expected_.zhs_ : fixture.expected_.coreas_;
          REQUIRE(actual.size() == expected.size());
          for (std::size_t observer = 0; observer < expected.size(); ++observer) {
            std::array<std::vector<double> const*, 3> a{
                &actual[observer].x_, &actual[observer].y_, &actual[observer].z_};
            std::array<std::vector<double> const*, 3> e{
                &expected[observer].x_, &expected[observer].y_, &expected[observer].z_};
            for (unsigned axis = 0; axis < 3; ++axis) {
              REQUIRE(a[axis]->size() == e[axis]->size());
              double scale = 0., error = 0.;
              for (std::size_t i = 0; i < a[axis]->size(); ++i) {
                REQUIRE(std::isfinite((*a[axis])[i]));
                scale = std::max(scale, std::abs((*e[axis])[i]));
                error = std::max(error, std::abs((*a[axis])[i] - (*e[axis])[i]));
              }
              CAPTURE(algorithm, observer, axis, scale, error);
              REQUIRE(error <= (algorithm ? 2.e-27 : 2.e-18) + 2.e-8 * scale);
            }
          }
        }
      }
      REQUIRE(cr::same_radio_physics(c, c));
      auto different = c;
      different.propagation_.spherical_.radiusM_ += 1.;
      REQUIRE_FALSE(cr::same_radio_physics(c, different));
      different = c;
      different.propagation_.spherical_.integralHeightCount_ = 0;
      REQUIRE_THROWS_AS(Accumulator::projectedDeviceBytes(different),
                        std::invalid_argument);
      different = c;
      different.propagation_.homogeneousRefractiveIndex_ = 1.5;
      REQUIRE_THROWS_AS(Accumulator::projectedDeviceBytes(different),
                        std::invalid_argument);
    }
  }
}
