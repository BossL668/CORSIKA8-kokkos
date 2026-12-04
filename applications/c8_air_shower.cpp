/*
 * (c) Copyright 2018 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

/* clang-format off */
// InteractionCounter used boost/histogram, which
// fails if boost/type_traits have been included before. Thus, we have
// to include it first...
#include <corsika/framework/process/InteractionCounter.hpp>
/* clang-format on */
#include <corsika/framework/core/Cascade.hpp>
#include <corsika/framework/core/EnergyMomentumOperations.hpp>
#include <corsika/framework/core/Logging.hpp>
#include <corsika/framework/core/PhysicalUnits.hpp>
#include <corsika/framework/geometry/PhysicalGeometry.hpp>
#include <corsika/framework/geometry/Plane.hpp>
#include <corsika/framework/geometry/Sphere.hpp>
#include <corsika/framework/process/DynamicInteractionProcess.hpp>
#include <corsika/framework/process/ProcessSequence.hpp>
#include <corsika/framework/process/SwitchProcessSequence.hpp>
#include <corsika/framework/random/RNGManager.hpp>
#include <corsika/kokkos/application/cascade/WorkerSession.hpp>
#include <corsika/kokkos/application/cascade/atmosphere/AtmosphereConfigWriter.hpp>
#include <corsika/kokkos/radio/AntennaLayout.hpp>
#include <corsika/framework/random/PowerLawDistribution.hpp>
#include <corsika/framework/utility/CorsikaFenv.hpp>
#include <corsika/framework/utility/SaveBoostHistogram.hpp>

#include <corsika/modules/writers/EnergyLossWriter.hpp>
#include <corsika/modules/writers/InteractionWriter.hpp>
#include <corsika/modules/writers/LongitudinalWriter.hpp>
#include <corsika/modules/writers/ProductionWriter.hpp>
#include <corsika/modules/writers/PrimaryWriter.hpp>
#include <corsika/modules/writers/SubWriter.hpp>
#include <corsika/output/OutputManager.hpp>

#include <corsika/media/CORSIKA7Atmospheres.hpp>
#include <corsika/media/Environment.hpp>
#include <corsika/media/GeomagneticModel.hpp>
#include <corsika/media/GladstoneDaleRefractiveIndex.hpp>
#include <corsika/media/LinearTabulatedRefractiveIndex.hpp>
#include <corsika/media/HomogeneousMedium.hpp>
#include <corsika/media/IMagneticFieldModel.hpp>
#include <corsika/media/LayeredSphericalAtmosphereBuilder.hpp>
#include <corsika/media/MediumPropertyModel.hpp>
#include <corsika/media/NuclearComposition.hpp>
#include <corsika/media/ShowerAxis.hpp>
#include <corsika/media/UniformMagneticField.hpp>

#include <corsika/modules/BetheBlochPDG.hpp>
#include <corsika/modules/Epos.hpp>
#include <corsika/modules/ObservationPlane.hpp>
#include <corsika/modules/PROPOSAL.hpp>
#include <corsika/modules/ParticleCut.hpp>
#include <corsika/modules/Pythia8.hpp>
#include <corsika/modules/QGSJetII.hpp>
#include <corsika/modules/QGSJetIII.hpp>
#include <corsika/modules/Sibyll.hpp>
#include <corsika/modules/Sophia.hpp>
#include <corsika/modules/StackInspector.hpp>
#include <corsika/modules/thinning/EMThinning.hpp>
#include <corsika/modules/LongitudinalProfile.hpp>
#include <corsika/modules/ProductionProfile.hpp>

// for ICRC2023
#ifdef WITH_FLUKA
#include <corsika/modules/FLUKA.hpp>
#else
#include <corsika/modules/UrQMD.hpp>
#endif
#include <corsika/modules/TAUOLA.hpp>

#include <corsika/modules/radio/CoREAS.hpp>
#include <corsika/modules/radio/RadioProcess.hpp>
#include <corsika/modules/radio/RadioPropagationOptions.hpp>
#include <corsika/modules/radio/ZHS.hpp>
#include <corsika/modules/radio/observers/Observer.hpp>
#include <corsika/modules/radio/observers/TimeDomainObserver.hpp>
#include <corsika/modules/radio/detectors/ObserverCollection.hpp>
#include <corsika/modules/radio/propagators/ConfigurableRadioPropagator.hpp>

#include <corsika/setup/SetupStack.hpp>
#include <corsika/setup/SetupTrajectory.hpp>
#include <corsika/setup/SetupC7trackedParticles.hpp>

#include <boost/filesystem.hpp>

#include <CLI/App.hpp>
#include <CLI/Config.hpp>
#include <CLI/Formatter.hpp>

#include <array>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <corsika/kokkos/application/cascade/CascadeExtension.hpp>
#include <corsika/kokkos/application/ExecutionSelection.hpp>

using namespace corsika;
using namespace std;
namespace air = corsika::kokkos::application;

using EnvironmentInterface =
    IRefractiveIndexModel<IMediumPropertyModel<IMagneticFieldModel<IMediumModel>>>;
using EnvType = Environment<EnvironmentInterface>;
using StackType = setup::HybridStack<EnvType>;
using TrackingType = setup::Tracking;
using Particle = StackType::particle_type;

//
// This is the main example application which runs EAS with fairly standard settings
// w.r.t. what was implemented in CORSIKA 7. Users may want to change some of the
// specifics (observation altitude, magnetic field, energy cuts, etc.), but this
// example is the most physics-complete one and should be used for full simulations
// of particle cascades in air
//

long registerRandomStreams(long seed) {
  RNGManager<>::getInstance().registerRandomStream("cascade");
  RNGManager<>::getInstance().registerRandomStream("qgsjet");
  RNGManager<>::getInstance().registerRandomStream("qgsjetIII");
  RNGManager<>::getInstance().registerRandomStream("sibyll");
  RNGManager<>::getInstance().registerRandomStream("sophia");
  RNGManager<>::getInstance().registerRandomStream("epos");
  RNGManager<>::getInstance().registerRandomStream("pythia");
  RNGManager<>::getInstance().registerRandomStream("urqmd");
  RNGManager<>::getInstance().registerRandomStream("fluka");
  RNGManager<>::getInstance().registerRandomStream("proposal");
  RNGManager<>::getInstance().registerRandomStream("thinning");
  RNGManager<>::getInstance().registerRandomStream("primary_particle");
  if (seed == 0) {
    std::random_device rd;
    seed = rd();
    CORSIKA_LOG_INFO("random seed (auto) {}", seed);
  } else {
    CORSIKA_LOG_INFO("random seed {}", seed);
  }
  RNGManager<>::getInstance().setSeed(seed);
  return seed;
}

template <typename T>
using MyExtraEnv =
    GladstoneDaleRefractiveIndex<MediumPropertyModel<UniformMagneticField<T>>>;

template <typename T>
using TabulatedExtraEnv =
    LinearTabulatedRefractiveIndex<MediumPropertyModel<UniformMagneticField<T>>>;

std::vector<std::tuple<double, double, double>> read_antenna_positions(
    std::string const& filename) {
  std::vector<std::tuple<double, double, double>> antennas;
  if (filename.empty()) return antennas;
  std::ifstream input(filename);
  if (!input.is_open()) {
    CORSIKA_LOG_WARN("Cannot open antenna coordinate file: {}", filename);
    return antennas;
  }

  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line.front() == '#') { continue; }
    std::stringstream fields(line);
    double north_m = 0.;
    double west_m = 0.;
    double up_m = 0.;
    if (fields >> north_m >> west_m >> up_m) {
      antennas.emplace_back(north_m, west_m, up_m);
    }
  }
  CORSIKA_LOG_INFO("Loaded {} antenna positions from {}", antennas.size(), filename);
  return antennas;
}

int main(int argc, char** argv) try {
  auto const executionMode = air::select_execution(argc, argv);
  if (executionMode.isCoordinated())
    return executionMode.runCoordinator(argc, argv, true);
  // the main command line description
  CLI::App app{"Simulate standard (downgoing) showers with CORSIKA 8."};

  CORSIKA_LOG_INFO(
      "Please cite the following references when using CORSIKA 8:\n"
      " - \"Towards a Next Generation of CORSIKA: A Framework for the Simulation of "
      "Particle Cascades in Astroparticle Physics\", Comput. Softw. Big Sci. 3 (2019) "
      "2, https://doi.org/10.1007/s41781-018-0013-0\n"
      " - \"Simulating radio emission from particle cascades with CORSIKA 8\", "
      "Astropart. Phys. 166 (2025) 103072, "
      "https://doi.org/10.1016/j.astropartphys.2024.103072\n"
      " - \"CORSIKA 8 (icrc2025)\", Zenodo, "
      "https://doi.org/10.5281/zenodo.18195386");

  //////// Primary options ////////

  // some options that we want to fill in
  int A, Z, nevent = 0;
  std::vector<double> cli_energy_range;

  // the following section adds the options to the parser

  // we start by definining a sub-group for the primary ID
  auto opt_Z = app.add_option("-Z", Z, "Atomic number for primary")
                   ->check(CLI::Range(0, 26))
                   ->group("Primary");
  auto opt_A = app.add_option("-A", A, "Atomic mass number for primary")
                   ->needs(opt_Z)
                   ->check(CLI::Range(1, 58))
                   ->group("Primary");
  app.add_option("-p,--pdg",
                 "PDG code for primary (p=2212, gamma=22, e-=11, nu_e=12, mu-=13, "
                 "nu_mu=14, tau=15, nu_tau=16).")
      ->excludes(opt_A)
      ->excludes(opt_Z)
      ->group("Primary");
  app.add_option("-E,--energy", "Primary energy in GeV")->default_val(0);
  app.add_option("--energy_range", cli_energy_range,
                 "Low and high values that define the range of the primary energy in GeV")
      ->expected(2)
      ->check(CLI::PositiveNumber)
      ->group("Primary");
  app.add_option("--eslope", "Spectral index for sampling energies, dN/dE = E^eSlope")
      ->default_val(-1.0)
      ->group("Primary");
  app.add_option("-z,--zenith", "Primary zenith angle (deg)")
      ->default_val(0.)
      ->check(CLI::Range(0., 90.))
      ->group("Primary");
  app.add_option("-a,--azimuth", "Primary azimuth angle (deg)")
      ->default_val(0.)
      ->check(CLI::Range(0., 360.))
      ->group("Primary");

  //////// Config options ////////

  std::map<std::string, AtmosphereId> atmosphereChoices{
      {"USStdBK", AtmosphereId::USStdBK}};
  std::string atmosphereName{"USStdBK"};
  app.add_option("--atmosphere", atmosphereName, "Five-layer density profile")
      ->check(CLI::IsMember(atmosphereChoices))
      ->default_val("USStdBK")
      ->group("Config");
  double seaLevelIndex = 1.000327;
  app.add_option("--sea-level-refractive-index", seaLevelIndex,
                 "Override the GD reference n at sea level; otherwise use the "
                 "selected profile's reference (USStdBK: 1.000327)")
      ->check(CLI::Range(1., 1.01))
      ->group("Radio");
  std::string refractivityFile;
  app.add_option(
         "--refractivity-file", refractivityFile,
         "Independent C8 table: height_km density_g_cm3 depth_g_cm2 n_minus_1; bypass GD")
      ->check(CLI::ExistingFile)
      ->excludes("--sea-level-refractive-index")
      ->group("Radio");
  std::string radioInterpolationName{"nearest"};
  app.add_option(
         "--radio-refractivity-interpolation", radioInterpolationName,
         "Lookup mode for tabulated radio refractivity: nearest or C7-style linear")
      ->check(CLI::IsMember({"nearest", "linear"}))
      ->default_val("nearest")
      ->group("Radio");
  std::string radioPropagationName{"flat"};
  app.add_option(
         "--radio-propagator", radioPropagationName,
         "Radio path algorithm: flat, curved (spherical straight rays), or numerical")
      ->check(CLI::IsMember({"flat", "curved", "numerical"}))
      ->default_val("flat")
      ->group("Radio");
  double radioNumericalStepM{100.};
  app.add_option("--radio-numerical-step", radioNumericalStepM,
                 "Step size in m for --radio-propagator numerical")
      ->check(CLI::Range(1., 1.e5))
      ->default_val(100.)
      ->group("Radio");

  std::string profile_crossings{"original-c8"};
  app.add_option("--profile-crossings", profile_crossings,
                 "Longitudinal counts only: both, forward (half-open), or "
                 "original-c8 (forward, closed endpoints); transport/radio unchanged")
      ->check(CLI::IsMember({"both", "forward", "original-c8"}))
      ->default_val("original-c8")
      ->group("Config");

  app.add_option("--emcut",
                 "Min. kin. energy of photons, electrons and "
                 "positrons in tracking (GeV)")
      ->default_val(0.5e-3)
      ->check(CLI::Range(0.000001, 1.e13))
      ->group("Config");
  app.add_option("--hadcut", "Min. kin. energy of hadrons in tracking (GeV)")
      ->default_val(0.3)
      ->check(CLI::Range(0.02, 1.e13))
      ->group("Config");
  app.add_option("--mucut", "Min. kin. energy of muons in tracking (GeV)")
      ->default_val(0.3)
      ->check(CLI::Range(0.000001, 1.e13))
      ->group("Config");
  app.add_option("--taucut", "Min. kin. energy of tau leptons in tracking (GeV)")
      ->default_val(0.3)
      ->check(CLI::Range(0.000001, 1.e13))
      ->group("Config");
  app.add_option("--max-deflection-angle",
                 "maximal deflection angle in tracking in radians")
      ->default_val(0.2)
      ->check(CLI::Range(1.e-8, 1.))
      ->group("Config");
  std::string geomagnetic_model{"constant"};
  double geomagnetic_year{2027.};
  double siteLatitudeDeg{42.5527};
  double siteLongitudeDeg{86.4153816422};
  app.add_option("--site-latitude", siteLatitudeDeg,
                 "Geographic latitude for IGRF evaluation (degrees north)")
      ->check(CLI::Range(-90., 90.))
      ->group("Config");
  app.add_option("--site-longitude", siteLongitudeDeg,
                 "Geographic longitude for IGRF evaluation (degrees east)")
      ->check(CLI::Range(-180., 180.))
      ->group("Config");
  app.add_option("--geomagnetic-model", geomagnetic_model,
                 "Magnetic field: original constant field, or an explicit IGRF scene")
      ->check(CLI::IsMember({"constant", "IGRF13", "IGRF14"}))
      ->group("Config");
  app.add_option("--geomagnetic-year", geomagnetic_year,
                 "Decimal year used to evaluate the selected IGRF model")
      ->check(CLI::Range(1900., 2030.))
      ->group("Config");
  bool track_neutrinos = false;
  app.add_flag("--track-neutrinos", track_neutrinos, "switch on tracking of neutrinos")
      ->group("Config");

  air::CascadeExtension backend{app};

  //////// Misc options ////////

  app.add_option("--neutrino-interaction-type",
                 "charged (CC) or neutral current (NC) or both")
      ->default_val("both")
      ->check(CLI::IsMember({"neutral", "NC", "charged", "CC", "both"}))
      ->group("Misc.");
  app.add_option("--observation-level",
                 "Height above earth radius of the observation level (in m)")
      ->default_val(0.)
      ->check(CLI::Range(-1.e3, 1.e5))
      ->group("Config");
  app.add_option("--injection-height",
                 "Height above earth radius of the injection point (in m)")
      ->default_val(112.75e3)
      ->check(CLI::Range(-1.e3, 1.e6))
      ->group("Config");
  app.add_option("--shower-core-x", "X coordinate of the shower core position (in m)")
      ->default_val(0.)
      ->group("Config");
  app.add_option("--shower-core-y", "Y coordinate of the shower core position (in m)")
      ->default_val(0.)
      ->group("Config");
  app.add_option("-N,--nevent", nevent, "The number of events/showers to run.")
      ->default_val(1)
      ->check(CLI::PositiveNumber)
      ->group("Library/Output");
  app.add_option("-f,--filename", "Filename for output library.")
      ->required()
      ->default_val("corsika_library")
      ->check(CLI::NonexistentPath)
      ->group("Library/Output");
  bool compressOutput = false;
  app.add_flag("--compress", compressOutput, "Compress the output directory to a tarball")
      ->group("Library/Output");
  app.add_option("-s,--seed", "The random number seed.")
      ->default_val(0)
      ->check(CLI::NonNegativeNumber)
      ->group("Misc.");
  bool force_interaction = false;
  app.add_flag("--force-interaction", force_interaction,
               "Force the location of the first interaction.")
      ->group("Misc.");
  bool force_decay = false;
  app.add_flag("--force-decay", force_decay, "Force the primary to immediately decay")
      ->group("Misc.");
  bool disable_interaction_hists = false;
  app.add_flag("--disable-interaction-histograms", disable_interaction_hists,
               "Store interaction histograms")
      ->group("Misc.");
  app.add_option("-v,--verbosity", "Verbosity level: warn, info, debug, trace.")
      ->default_val("info")
      ->check(CLI::IsMember({"warn", "info", "debug", "trace"}))
      ->group("Misc.");
  app.add_option("-M,--hadronModel", "High-energy hadronic interaction model")
      ->default_val("SIBYLL-2.3d")
      ->check(CLI::IsMember(
          {"SIBYLL-2.3d", "QGSJet-II.04", "QGSJet-III", "EPOS-LHC", "Pythia8"}))
      ->group("Misc.");
  app.add_option("-T,--hadronModelTransitionEnergy",
                 "Transition between high-/low-energy hadronic interaction "
                 "model in GeV")
      ->default_val(std::pow(10, 1.9)) // 79.4 GeV
      ->check(CLI::NonNegativeNumber)
      ->group("Misc.");

  //////// Thinning options ////////

  app.add_option("--emthin",
                 "fraction of primary energy at which thinning of EM particles starts")
      ->default_val(1.e-6)
      ->check(CLI::Range(0., 1.))
      ->group("Thinning");
  app.add_option("--max-weight",
                 "maximum weight for thinning of EM particles (0 to select Kobal's "
                 "optimum times 0.5)")
      ->default_val(0)
      ->check(CLI::NonNegativeNumber)
      ->group("Thinning");
  bool multithin = false;
  app.add_flag("--multithin", multithin, "keep thinned particles (with weight=0)")
      ->group("Thinning");
  app.add_option("--ring", "concentric ring of star shape pattern of observers")
      ->default_val(0)
      ->check(CLI::Range(0, 20))
      ->group("Radio");
  std::string antennaPatternOption{"starship"};
  app.add_option("--antenna-pattern", antennaPatternOption,
                 "Generated antenna layout: starship, dense, adaptive, one-arm, "
                 "21cma-test161, 21cma-ring169, or none")
      ->check(CLI::IsMember({"starship", "dense", "adaptive", "one-arm", "21cma-test161",
                             "21cma-ring169", "none"}))
      ->default_val("starship")
      ->group("Radio");
  double antennaMaxRadiusM{500.};
  app.add_option("--antenna-max-radius", antennaMaxRadiusM,
                 "Maximum radius of a generated antenna layout in m")
      ->check(CLI::Range(1., 1.e6))
      ->default_val(500.)
      ->group("Radio");
  double antennaRingHalfWidthM{40.};
  app.add_option("--antenna-ring-half-width", antennaRingHalfWidthM,
                 "Half-width of the adaptive Cherenkov ring band in m")
      ->check(CLI::Range(0., 1.e6))
      ->default_val(40.)
      ->group("Radio");
  std::size_t antennaRingRadialCount{13};
  app.add_option("--antenna-ring-radial-count", antennaRingRadialCount,
                 "Number of radial samples in the adaptive ring band")
      ->check(CLI::Range(1, 10000))
      ->default_val(13)
      ->group("Radio");
  std::size_t antennaSparseRadialCount{4};
  app.add_option("--antenna-sparse-radial-count", antennaSparseRadialCount,
                 "Number of radial samples in each adaptive sparse zone")
      ->check(CLI::Range(1, 10000))
      ->default_val(4)
      ->group("Radio");
  double antennaRingAzimuthStepDeg{15.};
  app.add_option("--antenna-ring-azimuth-step", antennaRingAzimuthStepDeg,
                 "Azimuth spacing near the adaptive ring in degrees")
      ->check(CLI::Range(0.001, 360.))
      ->default_val(15.)
      ->group("Radio");
  double antennaSparseAzimuthStepDeg{45.};
  app.add_option("--antenna-sparse-azimuth-step", antennaSparseAzimuthStepDeg,
                 "Azimuth spacing in adaptive sparse zones in degrees")
      ->check(CLI::Range(0.001, 360.))
      ->default_val(45.)
      ->group("Radio");
  double antennaOneArmLengthM{300.};
  app.add_option("--antenna-one-arm-length", antennaOneArmLengthM,
                 "Length of the generated one-arm layout in m")
      ->check(CLI::Range(0., 1.e6))
      ->default_val(300.)
      ->group("Radio");
  std::size_t antennaOneArmCount{150};
  app.add_option("--antenna-one-arm-count", antennaOneArmCount,
                 "Number of positions in the generated one-arm layout")
      ->check(CLI::Range(1, 100000))
      ->default_val(150)
      ->group("Radio");
  app.add_option("--antenna-file", "Path to antenna positions in NWU coordinates (m)")
      ->default_val("")
      ->group("Radio");
  // parse the command line options into the variables
  CLI11_PARSE(app, argc, argv);
  auto const radioInterpolation = radioInterpolationName == "linear"
                                      ? radio::RefractivityInterpolation::Linear
                                      : radio::RefractivityInterpolation::Nearest;
  auto const radioPropagation = radioPropagationName == "numerical"
                                    ? radio::PropagationMode::Numerical
                                    : radioPropagationName == "curved"
                                          ? radio::PropagationMode::Curved
                                          : radio::PropagationMode::Flat;
  if (radioPropagation == radio::PropagationMode::Numerical &&
      app["--radio-backend"]->as<std::string>() == "kokkos") {
    CORSIKA_LOG_ERROR(
        "--radio-propagator numerical is available on the native C8 radio path; "
        "Kokkos supports flat and curved tables with selectable interpolation.");
    return EXIT_FAILURE;
  }
  auto const atmosphereId = atmosphereChoices.at(atmosphereName);
  if (!backend.prepare(executionMode.devices(), argv[0])) return EXIT_FAILURE;

  if (app.count("--verbosity")) {
    auto const loglevel = app["--verbosity"]->as<std::string>();
    if (loglevel == "warn") {
      logging::set_level(logging::level::warn);
    } else if (loglevel == "info") {
      logging::set_level(logging::level::info);
    } else if (loglevel == "debug") {
      logging::set_level(logging::level::debug);
    } else if (loglevel == "trace") {
#ifndef _C8_DEBUG_
      CORSIKA_LOG_ERROR("trace log level requires a Debug build.");
      return 1;
#endif
      logging::set_level(logging::level::trace);
    }
  }

  // check that we got either PDG or A/Z
  // this can be done with option_groups but the ordering
  // gets all messed up
  if (app.count("--pdg") == 0) {
    if ((app.count("-A") == 0) || (app.count("-Z") == 0)) {
      CORSIKA_LOG_ERROR("If --pdg is not provided, then both -A and -Z are required.");
      return 1;
    }
  }

  // initialize random number sequence(s)
  auto seed = registerRandomStreams(app["--seed"]->as<long>());

  /* === START: SETUP ENVIRONMENT AND ROOT COORDINATE SYSTEM === */
  EnvType env;
  CoordinateSystemPtr const& rootCS = env.getCoordinateSystem();
  Point const center{rootCS, 0_m, 0_m, 0_m};
  Point const surface_{rootCS, 0_m, 0_m, constants::EarthRadius::Mean};

  // Site coordinates are independent of the density and refractivity models.
  double const siteAltitudeM = app["--observation-level"]->as<double>();
  MagneticFieldVector cma21_field{rootCS, 50_uT, 0_T, 0_T};
  if (geomagnetic_model != "constant") {
    auto const geomagnetic_path = corsika_data("GeoMag/" + geomagnetic_model + ".COF");
    if (!boost::filesystem::exists(geomagnetic_path)) {
      CORSIKA_LOG_CRITICAL("Geomagnetic coefficient file does not exist: {}",
                           geomagnetic_path.string());
      return EXIT_FAILURE;
    }
    GeomagneticModel igrf(center, geomagnetic_path);
    cma21_field = igrf.getField(geomagnetic_year, siteAltitudeM * 1_m, siteLatitudeDeg,
                                siteLongitudeDeg);
    CORSIKA_LOG_INFO("IGRF site: latitude {} deg, longitude {} deg, altitude {} m",
                     siteLatitudeDeg, siteLongitudeDeg, siteAltitudeM);
  }

  // Both native transport and Kokkos export consume this same environment.
  // Read the selected atmosphere's sea-level density once, before creating any layer.
  auto const seaLevelDensity = get_atmosphere_sea_level_density(atmosphereId);
  std::shared_ptr<RefractiveIndexTable const> refractivityTable;
  if (!refractivityFile.empty()) {
    refractivityTable = std::make_shared<RefractiveIndexTable>(refractivityFile);
    double const top =
        atmosphereParameterList[static_cast<uint8_t>(atmosphereId)].back().altitude / 1_m;
    if (refractivityTable->getMaximumHeightM() < top) {
      CORSIKA_LOG_ERROR("Refractivity table must cover the atmosphere top");
      return EXIT_FAILURE;
    }
    create_5layer_atmosphere<EnvironmentInterface, TabulatedExtraEnv>(
        env, atmosphereId, center, refractivityTable, center,
        constants::EarthRadius::Mean, Medium::AirDry1Atm, cma21_field);
    CORSIKA_LOG_INFO("Atmosphere: {}; independent refractivity table: {}", atmosphereName,
                     refractivityFile);
  } else {
    create_5layer_atmosphere<EnvironmentInterface, MyExtraEnv>(
        env, atmosphereId, center, seaLevelIndex, seaLevelDensity, Medium::AirDry1Atm,
        cma21_field);
    CORSIKA_LOG_INFO("Atmosphere: {}; sea-level GD reference n = {:.17g}", atmosphereName,
                     seaLevelIndex);
  }

  /* === END: SETUP ENVIRONMENT AND ROOT COORDINATE SYSTEM === */

  /* === START: CONSTRUCT PRIMARY PARTICLE === */

  // parse the primary ID as a PDG or A/Z code
  Code beamCode;

  // check if we want to use a PDG code instead
  if (app.count("--pdg") > 0) {
    beamCode = convert_from_PDG(PDGCode(app["--pdg"]->as<int>()));
  } else {
    // check manually for proton and neutrons
    if ((A == 1) && (Z == 1))
      beamCode = Code::Proton;
    else if ((A == 1) && (Z == 0))
      beamCode = Code::Neutron;
    else
      beamCode = get_nucleus_code(A, Z);
  }

  HEPEnergyType eMin = 0_GeV;
  HEPEnergyType eMax = 0_GeV;
  // check the particle energy parameters
  if (app["--energy"]->as<double>() > 0.0) {
    eMin = app["--energy"]->as<double>() * 1_GeV;
    eMax = app["--energy"]->as<double>() * 1_GeV;
  } else if (cli_energy_range.size()) {
    if (cli_energy_range[0] > cli_energy_range[1]) {
      CORSIKA_LOG_WARN(
          "Energy range lower bound is greater than upper bound. swapping...");
      eMin = cli_energy_range[1] * 1_GeV;
      eMax = cli_energy_range[0] * 1_GeV;
    } else {
      eMin = cli_energy_range[0] * 1_GeV;
      eMax = cli_energy_range[1] * 1_GeV;
    }
  } else {
    CORSIKA_LOG_CRITICAL(
        "Must set either the (--energy) flag or the (--energy_range) flag to "
        "positive value(s)");
    return 0;
  }

  // direction of the shower in (theta, phi) space
  auto const thetaRad = app["--zenith"]->as<double>() / 180. * M_PI;
  auto const phiRad = app["--azimuth"]->as<double>() / 180. * M_PI;

  auto const [nx, ny, nz] = std::make_tuple(sin(thetaRad) * cos(phiRad),
                                            sin(thetaRad) * sin(phiRad), -cos(thetaRad));
  auto propDir = DirectionVector(rootCS, {nx, ny, nz});
  /* === END: CONSTRUCT PRIMARY PARTICLE === */

  /* === START: CONSTRUCT GEOMETRY === */
  auto const observationHeight =
      app["--observation-level"]->as<double>() * 1_m + constants::EarthRadius::Mean;
  auto const injectionHeight =
      app["--injection-height"]->as<double>() * 1_m + constants::EarthRadius::Mean;
  auto const t = -observationHeight * cos(thetaRad) +
                 sqrt(-static_pow<2>(sin(thetaRad) * observationHeight) +
                      static_pow<2>(injectionHeight));
  auto const showerCoreX = app["--shower-core-x"]->as<double>() * 1_m;
  auto const showerCoreY = app["--shower-core-y"]->as<double>() * 1_m;
  Point const showerCore{rootCS, showerCoreX, showerCoreY, observationHeight};
  Point const injectionPos =
      showerCore + DirectionVector{rootCS,
                                   {-sin(thetaRad) * cos(phiRad),
                                    -sin(thetaRad) * sin(phiRad), cos(thetaRad)}} *
                       t;

  // we make the axis much longer than the inj-core distance since the
  // profile will go beyond the core, depending on zenith angle
  ShowerAxis const showerAxis{injectionPos, (showerCore - injectionPos) * 1.2, env};
  auto const dX = 10_g / square(1_cm); // Binning of the writers along the shower axis
  /* === END: CONSTRUCT GEOMETRY === */

  std::stringstream args;
  for (int i = 0; i < argc; ++i) { args << argv[i] << " "; }

  air::RunEnvironmentConfig run_environment{
      geomagnetic_model,
      geomagnetic_year,
      siteLatitudeDeg,
      siteLongitudeDeg,
      siteAltitudeM,
      {cma21_field.getX(rootCS) / 1_T, cma21_field.getY(rootCS) / 1_T,
       cma21_field.getZ(rootCS) / 1_T},
      app["--max-deflection-angle"]->as<double>(),
      {showerCoreX / 1_m, showerCoreY / 1_m, observationHeight / 1_m},
      app["--antenna-file"]->as<std::string>()};
  backend.configure(run_environment);

  // create the output manager that we then register outputs with
  OutputManager output(app["--filename"]->as<std::string>(), seed, args.str(),
                       compressOutput);

  backend.registerOutput(output);

  // register energy losses as output
  auto dEdX = backend.energyLossWriter(showerAxis, dX);
  output.add("energyloss", dEdX);

  DynamicInteractionProcess<StackType> heModel;

  auto const all_elements = corsika::get_all_elements_in_universe(env);
  // have SIBYLL always for PROPOSAL photo-hadronic interactions
  auto sibyll = std::make_shared<corsika::sibyll::Interaction>(
      all_elements, corsika::setup::C7trackedParticles);

  if (auto const modelStr = app["--hadronModel"]->as<std::string>();
      modelStr == "SIBYLL-2.3d") {
    heModel = DynamicInteractionProcess<StackType>{sibyll};
  } else if (modelStr == "QGSJet-II.04") {
    heModel = DynamicInteractionProcess<StackType>{
        std::make_shared<corsika::qgsjetII::Interaction>()};
  } else if (modelStr == "QGSJet-III") {
    heModel = DynamicInteractionProcess<StackType>{
        std::make_shared<corsika::qgsjetIII::Interaction>()};
  } else if (modelStr == "EPOS-LHC") {
    heModel = DynamicInteractionProcess<StackType>{
        std::make_shared<corsika::epos::Interaction>(corsika::setup::C7trackedParticles)};
  } else if (modelStr == "Pythia8") {
    heModel = DynamicInteractionProcess<StackType>{
        std::make_shared<corsika::pythia8::Interaction>(
            corsika::setup::C7trackedParticles)};
  } else {
    CORSIKA_LOG_CRITICAL("invalid choice \"{}\"; also check argument parser", modelStr);
    return EXIT_FAILURE;
  }

  InteractionCounter heCounted{heModel};

  corsika::pythia8::Decay decayPythia;
  // tau decay via TAUOLA (hard coded to left handed)
  corsika::tauola::Decay decayTauola(corsika::tauola::Helicity::LeftHanded);

  struct IsTauSwitch {
    bool operator()(const Particle& p) const {
      return (p.getPID() == Code::TauMinus || p.getPID() == Code::TauPlus);
    }
  };

  auto decaySequence = make_select(IsTauSwitch(), decayTauola, decayPythia);

  // neutrino interactions with pythia (options are: NC, CC)
  bool NC = false;
  bool CC = false;
  if (auto const nuIntStr = app["--neutrino-interaction-type"]->as<std::string>();
      nuIntStr == "neutral" || nuIntStr == "NC") {
    NC = true;
    CC = false;
  } else if (nuIntStr == "charged" || nuIntStr == "CC") {
    NC = false;
    CC = true;
  } else if (nuIntStr == "both") {
    NC = true;
    CC = true;
  }
  corsika::pythia8::NeutrinoInteraction neutrinoPrimaryPythia(
      corsika::setup::C7trackedParticles, NC, CC);

  // hadronic photon interactions in resonance region
  corsika::sophia::InteractionModel sophia;

  HEPEnergyType const emcut = 1_GeV * app["--emcut"]->as<double>();
  HEPEnergyType const hadcut = 1_GeV * app["--hadcut"]->as<double>();
  HEPEnergyType const mucut = 1_GeV * app["--mucut"]->as<double>();
  HEPEnergyType const taucut = 1_GeV * app["--taucut"]->as<double>();
  ParticleCut<SubWriter<decltype(dEdX)>> cut(emcut, emcut, hadcut, mucut, taucut,
                                             !track_neutrinos, dEdX);

  // tell proposal that we are interested in all energy losses above the particle cut
  auto const prod_threshold = std::min({emcut, hadcut, mucut, taucut});
  set_energy_production_threshold(Code::Electron, prod_threshold);
  set_energy_production_threshold(Code::Positron, prod_threshold);
  set_energy_production_threshold(Code::Photon, prod_threshold);
  set_energy_production_threshold(Code::MuMinus, prod_threshold);
  set_energy_production_threshold(Code::MuPlus, prod_threshold);
  set_energy_production_threshold(Code::TauMinus, prod_threshold);
  set_energy_production_threshold(Code::TauPlus, prod_threshold);

  // energy threshold for high energy hadronic model. Affects LE/HE switch for
  // hadron interactions and the hadronic photon model in proposal
  HEPEnergyType const heHadronModelThreshold =
      1_GeV * app["--hadronModelTransitionEnergy"]->as<double>();

  auto emCascade = backend.interaction(env, sophia, sibyll->getHadronInteractionModel(),
                                       heHadronModelThreshold);

  // use BetheBlochPDG for hadronic continuous losses, and proposal otherwise
  corsika::proposal::ContinuousProcess<SubWriter<decltype(dEdX)>> emContinuousProposal(
      env, dEdX);
  BetheBlochPDG<SubWriter<decltype(dEdX)>> emContinuousBethe{dEdX};
  struct EMHadronSwitch {
    EMHadronSwitch() = default;
    bool operator()(const Particle& p) const { return is_hadron(p.getPID()); }
  };
  auto emContinuous =
      make_select(EMHadronSwitch(), emContinuousBethe, emContinuousProposal);

  auto profile = backend.longitudinalWriter(showerAxis, dX);
  output.add("profile", profile);
  LongitudinalProfile<SubWriter<decltype(profile)>> longprof{profile};

  ProductionWriter prod_profile{showerAxis, dX};
  output.add("production_profile", prod_profile);
  ProductionProfile<SubWriter<decltype(prod_profile)>> prodprof{prod_profile};

// for ICRC2023
#ifdef WITH_FLUKA
  corsika::fluka::Interaction leIntModel{all_elements};
#else
  corsika::urqmd::UrQMD leIntModel{};
#endif
  auto leIntCounted = backend.interactionCounter(leIntModel);

  // assemble all processes into an ordered process list
  struct EnergySwitch {
    HEPEnergyType cutE_;
    EnergySwitch(HEPEnergyType cutE)
        : cutE_(cutE) {}
    bool operator()(const Particle& p) const { return (p.getEnergyNN() < cutE_); }
  };
  auto hadronSequence =
      make_select(EnergySwitch(heHadronModelThreshold), leIntCounted, heCounted);

  // observation plane
  Plane const obsPlane(showerCore, DirectionVector(rootCS, {0., 0., 1.}));
  ObservationPlane<TrackingType, ParticleWriterParquet> observationLevel{
      obsPlane, DirectionVector(rootCS, {1., 0., 0.}),
      true,   // plane should "absorb" particles
      false}; // do not print z-coordinate
  // register ground particle output
  output.add("particles", observationLevel);

  PrimaryWriter<TrackingType, ParticleWriterParquet> primaryWriter(observationLevel);
  output.add("primary", primaryWriter);

  int ring_number{app["--ring"]->as<int>()};
  auto const radius_{ring_number * 25_m};
  const int rr_ = static_cast<int>(radius_ / 1_m);
  std::string const antennaFile = app["--antenna-file"]->as<std::string>();
  auto antenna_positions = read_antenna_positions(antennaFile);
  bool const antennaFileProvided = !antennaFile.empty();
  bool generatedAntennaLayout = false;
  bool const useLegacyRing =
      !antennaFileProvided && ring_number != 0 && app.count("--antenna-pattern") == 0;
  auto const antennaPattern = kokkos::radio::parseAntennaPattern(antennaPatternOption);
  if (!antennaFileProvided && !useLegacyRing &&
      antennaPattern != kokkos::radio::AntennaPattern::None) {
    kokkos::radio::AntennaLayoutConfig layoutConfig;
    layoutConfig.pattern_ = antennaPattern;
    layoutConfig.zenithRad_ = thetaRad;
    layoutConfig.azimuthRad_ = phiRad;
    layoutConfig.primaryEnergyGeV_ = eMin / 1_GeV;
    if (antennaPattern == kokkos::radio::AntennaPattern::Cma21Test161 &&
        (eMin != eMax || beamCode != Code::Proton)) {
      CORSIKA_LOG_ERROR("The 21CMA test layout requires a fixed proton primary energy");
      return EXIT_FAILURE;
    }
    if (antennaPattern == kokkos::radio::AntennaPattern::Cma21Ring169 && eMin != eMax) {
      CORSIKA_LOG_ERROR("The 21CMA ring layout requires a fixed primary energy");
      return EXIT_FAILURE;
    }
    layoutConfig.magneticField_ = {cma21_field.getX(rootCS) / 1_T,
                                   cma21_field.getY(rootCS) / 1_T,
                                   cma21_field.getZ(rootCS) / 1_T};
    layoutConfig.groundHeightM_ =
        (observationHeight - constants::EarthRadius::Mean) / 1_m;
    layoutConfig.maxRadiusM_ = antennaMaxRadiusM;
    layoutConfig.ringHalfWidthM_ = antennaRingHalfWidthM;
    layoutConfig.ringRadialCount_ = antennaRingRadialCount;
    layoutConfig.innerRadialCount_ = antennaSparseRadialCount;
    layoutConfig.outerRadialCount_ = antennaSparseRadialCount;
    layoutConfig.ringAzimuthStepDeg_ = antennaRingAzimuthStepDeg;
    layoutConfig.sparseAzimuthStepDeg_ = antennaSparseAzimuthStepDeg;
    layoutConfig.oneArmLengthM_ = antennaOneArmLengthM;
    layoutConfig.oneArmCount_ = antennaOneArmCount;
    try {
      auto const generated = kokkos::radio::makeAntennaLayout(layoutConfig);
      antenna_positions.reserve(generated.size());
      for (auto const& position : generated) {
        antenna_positions.emplace_back(position.northM_, position.westM_, position.upM_);
      }
      generatedAntennaLayout = true;
    } catch (std::exception const& error) {
      CORSIKA_LOG_ERROR("Cannot construct antenna layout '{}': {}", antennaPatternOption,
                        error.what());
      return EXIT_FAILURE;
    }
    CORSIKA_LOG_INFO("Generated '{}' antenna layout with {} positions",
                     kokkos::radio::antennaPatternName(antennaPattern),
                     antenna_positions.size());
    if (antennaPattern == kokkos::radio::AntennaPattern::Cma21Test161) {
      CORSIKA_LOG_INFO("21CMA test-layout geometrical ring estimate: {} m",
                       kokkos::radio::cherenkovRadius21Cma(thetaRad, eMin / 1_GeV));
    }
    if (antennaPattern == kokkos::radio::AntennaPattern::Cma21Ring169) {
      CORSIKA_LOG_INFO("21CMA 169-antenna geometrical ring estimate: {} m",
                       kokkos::radio::cherenkovRadius21Cma169(thetaRad, eMin / 1_GeV));
      if (thetaRad < 41.079914699013 * M_PI / 180. || eMin > 1.e9_GeV ||
          beamCode != Code::Proton) {
        CORSIKA_LOG_WARN(
            "21cma-ring169 is used outside its proton calibration domain "
            "(41.0799 to 75 degrees, 1e7 to 1e9 GeV)");
      }
    }
    if (antennaPattern == kokkos::radio::AntennaPattern::Adaptive) {
      CORSIKA_LOG_INFO("Empirical Cherenkov radius: {} m",
                       kokkos::radio::cherenkovRadius(thetaRad));
    }
  }

  // Radio observers and relevant information
  // the observer time variables
  const TimeType duration_{backend.radioWindowDurationNs() * 1_ns};
  const InverseTimeType sampleRate_{backend.radioSamplingRateGHz() * 1_GHz};

  // the observer collection for CoREAS and ZHS
  ObserverCollection<TimeDomainObserver> detectorCoREAS;
  ObserverCollection<TimeDomainObserver> detectorZHS;

  auto const showerCoreX_{showerCore.getCoordinates().getX()};
  auto const showerCoreY_{showerCore.getCoordinates().getY()};
  auto const centerX_{center.getCoordinates().getX()};
  auto const centerY_{center.getCoordinates().getY()};
  auto const injectionPosX_{injectionPos.getCoordinates().getX()};
  auto const injectionPosY_{injectionPos.getCoordinates().getY()};
  auto const injectionPosZ_{injectionPos.getCoordinates().getZ()};
  auto const triggerpoint_{Point(rootCS, injectionPosX_, injectionPosY_, injectionPosZ_)};

  if (!antenna_positions.empty()) {
    for (std::size_t index = 0; index < antenna_positions.size(); ++index) {
      auto const [north_m, west_m, up_m] = antenna_positions[index];
      auto const antennaOriginX = generatedAntennaLayout ? showerCoreX_ : centerX_;
      auto const antennaOriginY = generatedAntennaLayout ? showerCoreY_ : centerY_;
      auto const point{Point(rootCS, antennaOriginX + north_m * 1_m,
                             antennaOriginY + west_m * 1_m,
                             constants::EarthRadius::Mean + up_m * 1_m)};
      auto const trigger_time = (triggerpoint_ - point).getNorm() / constants::c -
                                backend.radioPretriggerNs() * 1_ns;

      TimeDomainObserver coreas_observer("CoREAS_Antenna_" + std::to_string(index), point,
                                         rootCS, trigger_time, duration_, sampleRate_,
                                         trigger_time);
      detectorCoREAS.addObserver(coreas_observer);

      TimeDomainObserver zhs_observer(
          "ZHS_Antenna_" + std::to_string(index), point, rootCS, trigger_time, duration_,
          sampleRate_, trigger_time, VectorPotentialWindowMode::RoundedBins);
      detectorZHS.addObserver(zhs_observer);
    }
  } else if (useLegacyRing) {
    // setup CoREAS observers - use the for loop for star shape pattern
    for (auto phi_1 = 0; phi_1 <= 315; phi_1 += 45) {
      auto phiRad_1 = phi_1 / 180. * M_PI;
      auto const point_1{Point(rootCS, showerCoreX_ + radius_ * cos(phiRad_1),
                               showerCoreY_ + radius_ * sin(phiRad_1),
                               constants::EarthRadius::Mean)};
      std::cout << "Observer point CoREAS: " << point_1 << std::endl;
      auto triggertime_1{(triggerpoint_ - point_1).getNorm() / constants::c};
      std::string name_1 = "CoREAS_R=" + std::to_string(rr_) +
                           "_m--Phi=" + std::to_string(phi_1) + "degrees";
      TimeDomainObserver observer_1(name_1, point_1, rootCS, triggertime_1, duration_,
                                    sampleRate_, triggertime_1);
      detectorCoREAS.addObserver(observer_1);
    }

    // setup ZHS observers - use the for loop for star shape pattern
    for (auto phi_ = 0; phi_ <= 315; phi_ += 45) {
      auto phiRad_ = phi_ / 180. * M_PI;
      auto const point_{Point(rootCS, showerCoreX_ + radius_ * cos(phiRad_),
                              showerCoreY_ + radius_ * sin(phiRad_),
                              constants::EarthRadius::Mean)};
      std::cout << "Observer point ZHS: " << point_ << std::endl;
      auto triggertime_{(triggerpoint_ - point_).getNorm() / constants::c};
      std::string name_ =
          "ZHS_R=" + std::to_string(rr_) + "_m--Phi=" + std::to_string(phi_) + "degrees";
      TimeDomainObserver observer_2(name_, point_, rootCS, triggertime_, duration_,
                                    sampleRate_, triggertime_,
                                    VectorPotentialWindowMode::RoundedBins);
      detectorZHS.addObserver(observer_2);
    }
  }
  LengthType const step = 1_m;
  // The native propagator adds a 1 km lower guard interval. A sea-level table
  // therefore uses a 1 km reference, so its first sampled altitude is exactly 0.
  // Numerical propagation has no flat table and can use the physical surface.
  Point const radioLowerLimit =
      refractivityTable && radioPropagation != radio::PropagationMode::Numerical
          ? Point(rootCS, 0_m, 0_m, constants::EarthRadius::Mean + 1_km)
          : surface_;
  using RadioPropagatorType = ConfigurableRadioPropagator<EnvType>;
  RadioPropagatorType TP(env, injectionPos, radioLowerLimit, step, radioPropagation,
                         radioInterpolation, radioNumericalStepM * 1_m);

  // initiate CoREAS
  RadioProcess<decltype(detectorCoREAS), CoREAS<decltype(detectorCoREAS), decltype(TP)>,
               decltype(TP)>
      coreas(detectorCoREAS, TP);

  // register CoREAS with the output manager
  output.add("CoREAS", coreas);

  // initiate ZHS
  RadioProcess<decltype(detectorZHS), ZHS<decltype(detectorZHS), decltype(TP)>,
               decltype(TP)>
      zhs(detectorZHS, TP);

  // register ZHS with the output manager
  output.add("ZHS", zhs);

  // make and register the first interaction writer
  InteractionWriter<setup::Tracking, ParticleWriterParquet> inter_writer(
      showerAxis, observationLevel);
  output.add("interactions", inter_writer);

  auto geometry =
      backend.geometry(env, rootCS, injectionPos, radioLowerLimit, step, showerAxis, dX);
  auto defaults = air::make_cascade_defaults(
      app, seed, eMax, beamCode, cut, prod_threshold, heHadronModelThreshold, multithin);
  defaults.atmosphereId_ = atmosphereId;
  defaults.radioRefractivityInterpolation_ = radioInterpolation;
  defaults.radioPropagationMode_ = radioPropagation;
  auto execution = backend.execution(geometry, defaults, emCascade, emContinuousProposal,
                                     coreas, zhs, heCounted, leIntCounted, output);

  air::AtmosphereConfigWriter atmosphereWriter(
      atmosphereName, atmosphereId, seaLevelIndex, seaLevelDensity,
      bool(app.count("--sea-level-refractive-index")), refractivityTable);
  output.add("atmosphere", atmosphereWriter);

  // trigger the output manager to open the library for writing
  output.startOfLibrary();
  corsika::kokkos::application::WorkerSession workerSession;
  workerSession.ready(decayPythia, heCounted, leIntCounted);

  // loop over each shower
  for (int i_shower = 1; i_shower < nevent + 1; i_shower++) {

    if (!workerSession.next(backend, execution, output, seed)) break;
    auto event = execution.shower(workerSession.isActive() ? 1 : i_shower);

    // randomize the primary energy
    double const eSlope = app["--eslope"]->as<double>();
    PowerLawDistribution<HEPEnergyType> powerLawRng(eSlope, eMin, eMax);
    HEPEnergyType const primaryTotalEnergy =
        (eMax == eMin) ? eMin
                       : powerLawRng(RNGManager<>::getInstance().getRandomStream(
                             "primary_particle"));

    auto const eKin = primaryTotalEnergy - get_mass(beamCode);

    // set up thinning based on primary parameters
    double const emthinfrac = app["--emthin"]->as<double>();
    double const configuredMaxWeight = app["--max-weight"]->as<double>();
    double const maxWeight = std::invoke([&]() {
      if (configuredMaxWeight > 0.)
        return configuredMaxWeight;
      else
        return 0.5 * emthinfrac * primaryTotalEnergy / 1_GeV;
    });
    EMThinning thinning{emthinfrac * primaryTotalEnergy, maxWeight, !multithin};

    // set up the stack inspector
    StackInspector<StackType> stackInspect(10000, false, primaryTotalEnergy);

    // assemble the final process sequence
    auto sequence =
        make_sequence(stackInspect, neutrinoPrimaryPythia, hadronSequence, decaySequence,
                      emCascade, prodprof, emContinuous, coreas, zhs, longprof,
                      observationLevel, inter_writer, thinning, cut);

    // The transport-identity stack is physically equivalent to the default
    // stack on the scalar path and supplies stable history keys on CUDA.
    TrackingType tracking(app["--max-deflection-angle"]->as<double>());
    StackType stack;

    // setup particle stack, and add primary particle
    stack.clear();

    // print our primary parameters all in one place
    CORSIKA_LOG_INFO("Primary name:         {}", beamCode);
    if (app["--pdg"]->count() > 0) {
      CORSIKA_LOG_INFO("Primary PDG ID:       {}", app["--pdg"]->as<int>());
    } else {
      CORSIKA_LOG_INFO("Primary Z/A:          {}/{}", Z, A);
    }
    CORSIKA_LOG_INFO("Primary Total Energy: {}", primaryTotalEnergy);
    CORSIKA_LOG_INFO("Primary Momentum:     {}",
                     calculate_momentum(primaryTotalEnergy, get_mass(beamCode)));
    CORSIKA_LOG_INFO("Primary Direction:    {}", propDir.getNorm());
    CORSIKA_LOG_INFO("Point of Injection:   {}", injectionPos.getCoordinates());
    CORSIKA_LOG_INFO("Shower Axis Length:   {}",
                     (showerCore - injectionPos).getNorm() * 1.2);

    // add the desired particle to the stack
    auto const primaryProperties =
        std::make_tuple(beamCode, eKin, propDir.normalized(), injectionPos, 0_ns);
    event.addPrimary(stack, primaryProperties);

    primaryWriter.recordPrimary(primaryProperties);

    auto EAS =
        event.cascade(tracking, sequence, output, stack, primaryTotalEnergy, maxWeight);
    if (force_interaction) {
      CORSIKA_LOG_INFO("Fixing first interaction at injection point.");
      EAS.forceInteraction();
    }
    if (force_decay) {
      CORSIKA_LOG_INFO("Forcing the primary to decay");
      EAS.forceDecay();
    }
    EAS.run();

    HEPEnergyType const Efinal =
        dEdX.getEnergyLost() + observationLevel.getEnergyGround();

    CORSIKA_LOG_INFO(
        "total energy budget (GeV): {} (dEdX={} ground={}), "
        "relative difference (%): {}",
        Efinal / 1_GeV, dEdX.getEnergyLost() / 1_GeV,
        observationLevel.getEnergyGround() / 1_GeV,
        (Efinal / primaryTotalEnergy - 1) * 100);

    if (!disable_interaction_hists) {
      CORSIKA_LOG_INFO("Saving interaction histograms");
      auto const hists = heCounted.getHistogram() + leIntCounted.getHistogram();

      // directory for output of interaction histograms
      string const outdir(output.getConfig()["path"].as<std::string>() +
                          "/interaction_hist");
      boost::filesystem::create_directories(outdir);

      string const labHist_file =
          outdir + "/inthist_lab_" + to_string(output.getEventId()) + ".npz";
      string const cMSHist_file =
          outdir + "/inthist_cms_" + to_string(output.getEventId()) + ".npz";
      save_hist(hists.labHist(), labHist_file, true);
      save_hist(hists.CMSHist(), cMSHist_file, true);
    }
  }

  // and finalize the output on disk
  workerSession.close(output);

  return EXIT_SUCCESS;
} catch (air::CascadeAborted const&) { return EXIT_FAILURE; }
