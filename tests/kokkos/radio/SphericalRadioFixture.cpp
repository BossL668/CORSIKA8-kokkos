/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#include "SphericalRadioFixture.hpp"
#include "../../common/AtmosphereTestSupport.hpp"
#include <corsika/media/LinearTabulatedRefractiveIndex.hpp>
#include <corsika/kokkos/radio/atmosphere/FlatAtmosphereConfig.hpp>
#include <corsika/kokkos/em/ParticleId.hpp>
#include <corsika/kokkos/em/algorithms/TransportMass.hpp>
#include <corsika/modules/radio/propagators/ConfigurableRadioPropagator.hpp>
#include <corsika/modules/radio/CoREAS.hpp>
#include <corsika/modules/radio/ZHS.hpp>
#include <corsika/modules/radio/detectors/ObserverCollection.hpp>
#include <corsika/modules/radio/observers/TimeDomainObserver.hpp>
#include <corsika/framework/core/Step.hpp>

namespace spherical_radio_test {
  using namespace corsika;
  template <typename T>
  using TableModel =
      LinearTabulatedRefractiveIndex<MediumPropertyModel<UniformMagneticField<T>>>;

  struct Particle {
    Point position_;
    DirectionVector direction_;
    Point const& getPosition() const { return position_; }
    DirectionVector const& getDirection() const { return direction_; }
    TimeType getTime() const { return 0_s; }
    HEPEnergyType getKineticEnergy() const { return 1_GeV; }
    Code getPID() const { return Code::Electron; }
    double getWeight() const { return 1.; }
  };

  Fixture makeFixture(bool independentTable,
                      radio::RefractivityInterpolation interpolation) {
    logging::set_level(logging::level::err);
    atmosphere_test::environment_type environment;
    auto const cs = environment.getCoordinateSystem();
    Point const center(cs, 0_m, 0_m, 0_m);
    if (independentTable) {
      auto indices = std::make_shared<RefractiveIndexTable const>(
          std::filesystem::path(REFDATADIR) / "refractivity_reference/independent.dat");
      create_5layer_atmosphere<atmosphere_test::interface_type, TableModel>(
          environment, AtmosphereId::USStdBK, center, indices, center,
          constants::EarthRadius::Mean, Medium::AirDry1Atm,
          MagneticFieldVector(cs, 0_T, 0_T, 0_T));
    } else {
      Environment<IMediumModel> density;
      create_5layer_atmosphere<IMediumModel>(density, AtmosphereId::USStdBK, center);
      auto const sea = atmosphere_test::point(cs, 0.);
      auto const rho = density.getUniverse()
                           ->getContainingNode(sea)
                           ->getModelProperties()
                           .getMassDensity(sea);
      create_5layer_atmosphere<atmosphere_test::interface_type, atmosphere_test::extras>(
          environment, AtmosphereId::USStdBK, center, 1.000327, rho, Medium::AirDry1Atm,
          MagneticFieldVector(cs, 0_T, 0_T, 0_T));
    }
    auto const lower = atmosphere_test::point(cs, 1000.);
    auto const upper = atmosphere_test::point(cs, 60000.);
    ConfigurableRadioPropagator<atmosphere_test::environment_type> propagator(
        environment, upper, lower, 1_m, radio::PropagationMode::Curved, interpolation);
    using Detector = ObserverCollection<TimeDomainObserver>;
    Detector coreasDetector, zhsDetector;
    auto const trigger = 55000_m / constants::c - 10_ns;
    for (double y : {0., 300., 1000.}) {
      Point const location(cs, 0_m, y * 1_m, constants::EarthRadius::Mean + 2650_m);
      TimeDomainObserver coreasObserver("antenna", location, cs, trigger, 500_ns, 5_GHz,
                                        trigger);
      TimeDomainObserver zhsObserver("antenna", location, cs, trigger, 500_ns, 5_GHz,
                                     trigger, VectorPotentialWindowMode::RoundedBins);
      coreasDetector.addObserver(coreasObserver);
      zhsDetector.addObserver(zhsObserver);
    }
    CoREAS<Detector, decltype(propagator)> coreas(coreasDetector, propagator);
    ZHS<Detector, decltype(propagator)> zhs(zhsDetector, propagator);
    Fixture fixture;
    for (double degrees : {15., 75., 85., 89.}) {
      double const theta = degrees * std::acos(-1.) / 180.;
      DirectionVector const direction(cs, {-std::sin(theta), 0., -std::cos(theta)});
      auto const core = atmosphere_test::point(cs, 2650.);
      Point const start = core - direction * 55000_m;
      Point const end = start + direction * 50_m;
      auto const duration = 50_m / (0.9999999 * constants::c);
      Particle particle{start, direction};
      StraightTrajectory trajectory(Line(start, (end - start) / duration), duration);
      Step<Particle> step(particle, trajectory);
      coreas.doContinuous(step, true);
      zhs.doContinuous(step, true);
      kokkos::LeptonTransportRecord record{};
      record.start_.pid_ = static_cast<int>(kokkos::EmPid::Electron);
      record.start_.energyGeV_ = 1. + kokkos::TransportElectronMassGeV;
      record.start_.weight_ = 1.;
      record.end_ = record.start_;
      record.end_.timeS_ = duration / 1_s;
      auto const p0 = start.getCoordinates(cs), p1 = end.getCoordinates(cs);
      auto const u = direction.getComponents(cs);
      for (unsigned i = 0; i < 3; ++i) {
        record.start_.positionM_[i] = p0[i] / 1_m;
        record.end_.positionM_[i] = p1[i] / 1_m;
        record.start_.direction_[i] = record.end_.direction_[i] = u[i];
      }
      fixture.tracks_.push_back(record);
    }
    fixture.config_ = kokkos::radio::atmosphere::make_radio_config(
        environment, upper, lower, 1_m, coreasDetector, zhsDetector, true, true,
        interpolation, radio::PropagationMode::Curved);
    for (auto const& o : coreasDetector.getObservers())
      fixture.expected_.coreas_.push_back(
          {o.getWaveformX(), o.getWaveformY(), o.getWaveformZ()});
    for (auto const& o : zhsDetector.getObservers())
      fixture.expected_.zhs_.push_back(
          {o.getWaveformX(), o.getWaveformY(), o.getWaveformZ()});

    for (double degrees : {0., 68., 75., 85., 87., 89., 90., 92.}) {
      for (double length : {.1, 99.9, 100., 1000., 55000.}) {
        double const theta = degrees * std::acos(-1.) / 180.;
        auto const destination = atmosphere_test::point(cs, 2650.);
        Point const source(
            cs, length * std::sin(theta) * .6_m, length * std::sin(theta) * .8_m,
            constants::EarthRadius::Mean + (2650. + length * std::cos(theta)) * 1_m);
        auto const path = propagator.propagate(0, source, destination).front();
        Query query{};
        auto const s = source.getCoordinates(cs), d = destination.getCoordinates(cs);
        for (unsigned i = 0; i < 3; ++i) {
          query.source_[i] = s[i] / 1_m;
          query.destination_[i] = d[i] / 1_m;
        }
        query.timeS_ = path.propagation_time_ / 1_s;
        query.sourceIndex_ = path.refractive_index_source_;
        query.destinationIndex_ = path.refractive_index_destination_;
        // Independent integration through the native environment, without any
        // spherical propagator table or interpolation routine.
        auto const count =
            2 *
            std::max(std::size_t{1}, static_cast<std::size_t>(std::ceil(length / 10.)));
        long double integral = 0.;
        for (std::size_t j = 0; j <= count; ++j) {
          auto const p = destination + (source - destination) * (double(j) / count);
          auto const& model =
              environment.getUniverse()->getContainingNode(p)->getModelProperties();
          integral += (j == 0 || j == count ? 1 : j % 2 ? 4 : 2) *
                      static_cast<long double>(model.getRefractiveIndex(p) - 1.);
        }
        auto const actualLength = (source - destination).getNorm() / 1_m;
        query.independentlyIntegratedTimeS_ =
            (actualLength + integral * actualLength / (3 * count)) /
            (constants::c / (1_m / 1_s));
        fixture.queries_.push_back(query);
      }
    }
    return fixture;
  }
} // namespace spherical_radio_test
