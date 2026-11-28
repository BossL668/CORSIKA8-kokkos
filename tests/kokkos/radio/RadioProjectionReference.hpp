/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#pragma once
// Frozen 41cdc543 production expressions. No receiving projection function is called.
#include <tests/kokkos/em/transport/TransportReference.hpp>
#include <Kokkos_Core.hpp>
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstddef>
namespace radio_reference {
  namespace scalar_constants {

    // Device-safe mirrors of the CURRENT scalar CORSIKA unit system, not a new
    // CODATA set. Host compile-time checks below prevent silent drift. PROPOSAL
    // masses, alpha, RE and LPM parameters retain their own calculator values.
    inline constexpr std::uint32_t Version = 1;
    inline constexpr double SpeedOfLightMPerS = 299792458.;
    inline constexpr double ElementaryChargeC = 1.6021766208e-19;
    inline constexpr double VacuumPermittivityFPerM = 8.8541878128e-12;
    inline constexpr double MagneticRigidityGeVPerTeslaMeter = 0.2997925146834389;

  } // namespace scalar_constants
  namespace gpu::em {
    using LeptonTransportRecord = ::transport_reference::LeptonTransportRecord;
    enum class EmPid : std::int32_t { Electron = 11, Positron = -11 };
    CORSIKA_HOST_DEVICE inline bool isElectronOrPositronPid(std::int32_t pid) {
      return pid == 11 || pid == -11;
    }
    inline constexpr double TransportElectronMassGeV = 5.109989e-4;
  } // namespace gpu::em

  struct RadioObserverSnapshot {
    double position_m[3]{};
    double start_time_s{};
    double duration_s{};
    double sample_rate_Hz{};
    std::uint64_t number_of_bins{};
  };

  /**
   * Host-owned copy of TabulatedFlatAtmospherePropagator's one-dimensional
   * refractivity model. Values intentionally preserve the scalar
   * implementation's nearest-bin lookup and endpoint extrapolation.
   */
  struct FlatAtmosphereRadioSnapshot {
    /** Zero retains the released atmospheric lookup. Positive values opt in
     * to exact homogeneous propagation (n R/c), with no altitude table.
     * The caller must ensure every entire ray stays in that homogeneous medium.
     */
    double homogeneous_refractive_index{};
    double minimum_height_m{};
    double maximum_height_m{};
    double step_m{};
    double inverse_step_per_m{};
    double slope_refractivity_lower{};
    double slope_integrated_refractivity_lower{};
    double slope_refractivity_upper{};
    double slope_integrated_refractivity_upper{};
    std::vector<double> refractivity{};
    std::vector<double> integrated_refractivity{};
    // Used by the existing accumulator oracle's selectable-lookup path.
    bool linear_interpolation{};
  };

  struct GpuRadioConfig {
    bool enabled{};
    bool coreas_enabled{true};
    bool zhs_enabled{true};
    /**
     * Accumulate waveform samples as checked signed fixed-point integers.
     * Integer addition is associative and therefore independent of CUDA
     * warp/block scheduling. This is the production default.
     */
    bool deterministic{true};
    /**
     * Absolute electric-field range reserved by the fixed-point
     * accumulator. ZHS potential samples use the equivalent range after
     * multiplication by each observer's sample rate.
     */
    double fixed_point_field_limit_V_per_m{1.};
    /**
     * Collect scalar-compatible electron/positron track diagnostics on the
     * device. This adds global reductions to every transport batch and is
     * therefore disabled for production runs unless explicitly requested.
     */
    bool track_diagnostics{};
    /**
     * Split every stock ZHS Fraunhofer subtrack into this many equal pieces.
     * The default preserves the released scalar/CUDA projection exactly.
     * Values above one are a validation control: they refine radio projection
     * without changing the transported shower or consuming random numbers.
     */
    std::uint32_t zhs_subtrack_refinement{1};
    FlatAtmosphereRadioSnapshot propagation{};
    std::vector<RadioObserverSnapshot> coreas_observers{};
    std::vector<RadioObserverSnapshot> zhs_observers{};
  };

  struct RadioWaveform {
    std::vector<double> x{};
    std::vector<double> y{};
    std::vector<double> z{};
  };

  /**
   * CoREAS arrays contain electric field samples. ZHS arrays contain vector
   * potential samples; the existing RadioProcess::endOfShower performs the
   * same finite difference as on the scalar path after these arrays are
   * merged into TimeDomainObserver.
   */
  struct GpuRadioWaveforms {
    std::vector<RadioWaveform> coreas{};
    std::vector<RadioWaveform> zhs{};
  };

  struct GpuRadioStatistics {
    std::uint64_t lepton_tracks{};
    std::uint64_t track_observer_pairs{};
    std::uint64_t fused_track_observer_pairs{};
    std::uint64_t coreas_contributions{};
    std::uint64_t zhs_contributions{};
    std::uint64_t zhs_subtracks{};
    std::uint64_t fixed_point_overflows{};
    bool track_diagnostics_enabled{};
    double weighted_segment_count{};
    double track_length_m{};
    double weighted_track_length_m{};
    double electron_weighted_track_length_m{};
    double positron_weighted_track_length_m{};
    double signed_charge_weighted_track_length_m{};
    double energy_weighted_track_length_GeV_m{};
    double maximum_segment_length_m{};
    double weighted_direction_change_rad{};
    double weighted_direction_change_squared_rad2{};
    double weighted_beta_deficit_track_length_m{};
    double weighted_time_residual_s{};
    double maximum_direction_change_rad{};
    std::array<double, 3> signed_charge_weighted_direction_change{};
    std::array<double, 15> weighted_track_length_by_kinetic_energy_m{};
    std::size_t device_bytes{};
    std::uint64_t host_to_device_bytes{};
    std::uint64_t host_tracks_enqueued{};
    std::uint64_t host_track_batches{};
    std::uint64_t device_to_host_bytes{};
    double device_time_ms{};
    double kernel_time_ms{};
    double transfer_time_ms{};
    std::uint64_t input_slot_waits{};
    double input_slot_host_wait_time_ms{};
    bool track_precompute_enabled{};
    std::uint32_t track_tile_size{};
    std::uint32_t observer_tile_size{};
    std::uint64_t track_precompute_batches{};
    std::uint64_t track_precomputed_records{};
    std::uint64_t direct_projection_batches{};
    std::uint64_t direct_projection_records{};
    std::uint64_t projection_tiles{};
    std::size_t track_workspace_bytes{};
    std::size_t maximum_track_batch{};
    double track_precompute_device_time_ms{};
    double projection_device_time_ms{};
  };

  inline constexpr double SpeedOfLightMPerS = scalar_constants::SpeedOfLightMPerS;
  inline constexpr double VacuumPermittivityFPerM =
      scalar_constants::VacuumPermittivityFPerM;
  // Keep the scalar CORSIKA constant exactly; do not substitute a newer
  // CODATA rounding here because radio replay uses the scalar result as its
  // oracle.
  inline constexpr double ElementaryChargeC = scalar_constants::ElementaryChargeC;
  inline constexpr double Pi = 3.141592653589793238462643383279502884;
  inline constexpr double EmConstant =
      1. / (4. * Pi * VacuumPermittivityFPerM * SpeedOfLightMPerS);
  inline constexpr double CoREASApproximationThreshold = 1.e-3;
  inline constexpr double FixedPointHeadroom = 0x1p62;
  inline constexpr double SignedIntegerLimit = 0x1p63;
  inline constexpr long long SignedIntegerMaximum = 9223372036854775807LL;
  inline constexpr long long SignedIntegerMinimum = (-9223372036854775807LL - 1LL);

  struct DeviceObserver {
    double position_m[3]{};
    double start_time_s{};
    double duration_s{};
    double sample_rate_Hz{};
    double fixed_point_scale{};
    double inverse_fixed_point_scale{};
    std::uint64_t number_of_bins{};
    std::uint64_t waveform_offset{};
  };

  struct DevicePropagation {
    double homogeneous_refractive_index{};
    double minimum_height_m{};
    double maximum_height_m{};
    double step_m{};
    double inverse_step_per_m{};
    double slope_refractivity_lower{};
    double slope_integrated_refractivity_lower{};
    double slope_refractivity_upper{};
    double slope_integrated_refractivity_upper{};
    double const* refractivity{};
    double const* integrated_refractivity{};
    std::size_t table_size{};
    std::uint32_t zhs_subtrack_refinement{1};
    bool linear_interpolation{};
  };

  struct DeviceWaveforms {
    double* floating_x{};
    double* floating_y{};
    double* floating_z{};
    long long* fixed_x{};
    long long* fixed_y{};
    long long* fixed_z{};
  };

  struct DeviceRadioCounters {
    unsigned long long coreas_contributions{};
    unsigned long long zhs_contributions{};
    unsigned long long zhs_subtracks{};
    unsigned long long valid_tracks{};
    unsigned long long fixed_point_overflows{};
    double weighted_segment_count{};
    double track_length_m{};
    double weighted_track_length_m{};
    double electron_weighted_track_length_m{};
    double positron_weighted_track_length_m{};
    double signed_charge_weighted_track_length_m{};
    double energy_weighted_track_length_GeV_m{};
    double maximum_segment_length_m{};
    double weighted_direction_change_rad{};
    double weighted_direction_change_squared_rad2{};
    double weighted_beta_deficit_track_length_m{};
    double weighted_time_residual_s{};
    double maximum_direction_change_rad{};
    double signed_charge_weighted_direction_change[3]{};
    double weighted_track_length_by_kinetic_energy_m[15]{};
  };

  struct Vec3 {
    double x{};
    double y{};
    double z{};
  };

  struct SignalPath {
    double propagation_time_s{};
    double refractive_index_source{};
    double refractive_index_destination{};
    double distance_m{};
    Vec3 emit{};
  };

  struct RadioTrackKinematics {
    Vec3 start{};
    Vec3 end{};
    Vec3 displacement{};
    Vec3 beta{};
    double start_time_s{};
    double end_time_s{};
    double duration_s{};
    double track_length_m{};
    double beta_module{};
    double constant{};
    std::uint32_t valid{};
  };

  CORSIKA_HOST_DEVICE inline double radioAbs(double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::fabs(value);
#else
    return std::fabs(value);
#endif
  }

  CORSIKA_HOST_DEVICE inline double radioSqrt(double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::sqrt(value);
#else
    return std::sqrt(value);
#endif
  }

  CORSIKA_HOST_DEVICE inline double radioFloor(double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::floor(value);
#else
    return std::floor(value);
#endif
  }

  CORSIKA_HOST_DEVICE inline double radioCeil(double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::ceil(value);
#else
    return std::ceil(value);
#endif
  }

  CORSIKA_HOST_DEVICE inline double radioAcos(double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::acos(value);
#else
    return std::acos(value);
#endif
  }

  CORSIKA_HOST_DEVICE inline bool radioFinite(double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ::isfinite(value);
#else
    return std::isfinite(value);
#endif
  }

  CORSIKA_HOST_DEVICE inline long long radioRound(double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return static_cast<long long>(::rint(value));
#else
    return static_cast<long long>(std::rint(value));
#endif
  }

  CORSIKA_HOST_DEVICE inline double radioMin(double left, double right) {
    return left < right ? left : right;
  }

  CORSIKA_HOST_DEVICE inline double radioMax(double left, double right) {
    return left > right ? left : right;
  }

  CORSIKA_HOST_DEVICE inline double observerNearestBin(double scaled_time) {
    // Scalar TimeDomainObserver/CoREAS add 0.5L, not a double 0.5.  A
    // double addition rounds nextafter(0.5,0)+0.5 to 1 and incorrectly
    // moves that contribution into the next bin. Split integer/fraction
    // to preserve scalar's extended-precision half-bin decision on GPUs.
    auto const integral = radioFloor(scaled_time);
    return integral + (scaled_time - integral >= 0.5 ? 1. : 0.);
  }

  CORSIKA_HOST_DEVICE inline Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
  }

  CORSIKA_HOST_DEVICE inline Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
  }

  CORSIKA_HOST_DEVICE inline Vec3 operator*(Vec3 a, double value) {
    return {a.x * value, a.y * value, a.z * value};
  }

  CORSIKA_HOST_DEVICE inline Vec3 operator/(Vec3 a, double value) {
    return {a.x / value, a.y / value, a.z / value};
  }

  CORSIKA_HOST_DEVICE inline double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
  }

  CORSIKA_HOST_DEVICE inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  }

  CORSIKA_HOST_DEVICE inline double norm(Vec3 value) {
    return radioSqrt(dot(value, value));
  }

  /**
   * Recover cancellation only where scalar CoREAS retries in long double.
   * GPUs do not provide an extended-precision long double, so retain the
   * product/sum round-off in a two-double expansion there.  This is not an
   * epsilon floor: a mathematically zero denominator is still zero.
   */
  CORSIKA_HOST_DEVICE inline double coReasDoppler(double index, Vec3 beta, Vec3 emit) {
    auto const ordinary = 1. - index * dot(beta, emit);
    if (ordinary != 0.) return ordinary;
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && \
    !defined(__SYCL_DEVICE_ONLY__)
    return static_cast<double>(1.L - static_cast<long double>(index) *
                                         (static_cast<long double>(beta.x) * emit.x +
                                          static_cast<long double>(beta.y) * emit.y +
                                          static_cast<long double>(beta.z) * emit.z));
#else
    auto const px = beta.x * emit.x;
    auto const py = beta.y * emit.y;
    auto const pz = beta.z * emit.z;
    auto const ex = ::fma(beta.x, emit.x, -px);
    auto const ey = ::fma(beta.y, emit.y, -py);
    auto const ez = ::fma(beta.z, emit.z, -pz);
    auto const xy = px + py;
    auto const xy_virtual = xy - px;
    auto const xy_error = (px - (xy - xy_virtual)) + (py - xy_virtual);
    auto const xyz = xy + pz;
    auto const xyz_virtual = xyz - xy;
    auto const xyz_error = (xy - (xyz - xyz_virtual)) + (pz - xyz_virtual);
    auto const low = ex + ey + ez + xy_error + xyz_error;
    auto const product = index * xyz;
    auto const product_error = ::fma(index, xyz, -product) + index * low;
    // Here product rounded to 1 in the ordinary calculation.  Sterbenz's
    // lemma makes this subtraction exact before restoring its residual.
    return (1. - product) - product_error;
#endif
  }

  CORSIKA_HOST_DEVICE inline bool makeRadioTrackKinematics(
      gpu::em::LeptonTransportRecord const& record, RadioTrackKinematics& track) {
    if (!gpu::em::isElectronOrPositronPid(record.start.pid)) return false;
    track.start = {record.start.position_m[0], record.start.position_m[1],
                   record.start.position_m[2]};
    track.end = {record.end.position_m[0], record.end.position_m[1],
                 record.end.position_m[2]};
    track.start_time_s = record.start.time_s;
    track.end_time_s = record.end.time_s;
    track.duration_s = track.end_time_s - track.start_time_s;
    track.displacement = track.end - track.start;
    track.track_length_m = norm(track.displacement);
    if (!(track.duration_s > 0.) || !(track.track_length_m > 0.)) return false;
    track.beta = track.displacement / (SpeedOfLightMPerS * track.duration_s);
    track.beta_module = track.track_length_m / (SpeedOfLightMPerS * track.duration_s);
    auto const charge =
        record.start.pid == static_cast<std::int32_t>(gpu::em::EmPid::Electron)
            ? -ElementaryChargeC
            : ElementaryChargeC;
    track.constant = charge * EmConstant * record.start.weight;
    track.valid = 1;
    return true;
  }

  CORSIKA_HOST_DEVICE inline double radioTabulatedInterpolate(
      double const* values, double const index, double const lower_slope,
      double const upper_slope, std::size_t const last_index) {
    if (index <= 0.) return values[0] + lower_slope * index;
    if (index >= static_cast<double>(last_index))
      return values[last_index] + upper_slope * (index - static_cast<double>(last_index));
    auto const lower = static_cast<std::size_t>(index);
    auto const fraction = index - static_cast<double>(lower);
    return (1. - fraction) * values[lower] + fraction * values[lower + 1];
  }

  CORSIKA_HOST_DEVICE inline SignalPath propagate(DevicePropagation const& table,
                                                  Vec3 source,
                                                  DeviceObserver const& observer) {
    auto const destination =
        Vec3{observer.position_m[0], observer.position_m[1], observer.position_m[2]};
    auto const displacement = destination - source;
    auto const distance = norm(displacement);
    auto const emit = displacement / distance;
    if (table.homogeneous_refractive_index > 0.) {
      auto const index = table.homogeneous_refractive_index;
      return {index * distance / SpeedOfLightMPerS, index, index, distance, emit};
    }
    auto const source_height =
        (source.z - table.minimum_height_m) * table.inverse_step_per_m;
    auto const destination_height =
        (destination.z - table.minimum_height_m) * table.inverse_step_per_m;
    auto const last = table.table_size - 1;

    if (table.linear_interpolation) {
      auto const refractivity_source = radioTabulatedInterpolate(
          table.refractivity, source_height, table.slope_refractivity_lower,
          table.slope_refractivity_upper, last);
      auto const refractivity_destination = radioTabulatedInterpolate(
          table.refractivity, destination_height, table.slope_refractivity_lower,
          table.slope_refractivity_upper, last);
      auto const integrated_source =
          radioTabulatedInterpolate(table.integrated_refractivity, source_height,
                                    table.slope_integrated_refractivity_lower,
                                    table.slope_integrated_refractivity_upper, last);
      auto const integrated_destination =
          radioTabulatedInterpolate(table.integrated_refractivity, destination_height,
                                    table.slope_integrated_refractivity_lower,
                                    table.slope_integrated_refractivity_upper, last);
      auto height = source.z - destination.z;
      if (height == 0.) height = 1.;
      auto const propagation_time =
          (1. + (integrated_source - integrated_destination) / height) * distance /
          SpeedOfLightMPerS;
      return {propagation_time, 1. + refractivity_source, 1. + refractivity_destination,
              distance, emit};
    }

    auto const destination_index = static_cast<std::size_t>(destination_height + 0.5);

    double refractive_index_source = 1.;
    double integrated_source = 1.;
    auto refractive_index_destination = table.refractivity[destination_index] + 1.;
    auto const integrated_destination = table.integrated_refractivity[destination_index];
    double height = 1.;

    if (source_height + 0.5 >= static_cast<double>(last)) {
      refractive_index_source =
          table.refractivity[last] +
          table.slope_refractivity_upper *
              radioAbs((source.z - table.maximum_height_m) * table.inverse_step_per_m) +
          1.;
      integrated_source = table.integrated_refractivity[last] +
                          table.slope_integrated_refractivity_upper *
                              radioAbs(table.maximum_height_m - source.z);
      height = source_height - destination_height;
    } else if (source_height + 0.5 < static_cast<double>(last) && source_height > 0.) {
      auto const source_index = static_cast<std::size_t>(source_height + 0.5);
      refractive_index_source = table.refractivity[source_index] + 1.;
      integrated_source = table.integrated_refractivity[source_index];
      height = static_cast<double>(static_cast<std::int64_t>(source_index) -
                                   static_cast<std::int64_t>(destination_index)) *
               table.step_m;
      if (height == 0.) height = 1.;
    } else if (source_height == 0.) {
      // The scalar propagator shadows both index variables at its exact
      // lower edge and returns their initial value, 1.  Preserve that
      // released behavior rather than silently changing it on devices.
      refractive_index_source = 1.;
      refractive_index_destination = 1.;
      integrated_source = table.integrated_refractivity[0];
      height = destination_height - source_height;
    } else {
      refractive_index_source = table.refractivity[0] +
                                table.slope_refractivity_lower * radioAbs(source_height) +
                                1.;
      integrated_source =
          table.integrated_refractivity[0] +
          table.slope_integrated_refractivity_lower * radioAbs(source_height);
      // Scalar's below-table branch likewise shadows the destination n.
      refractive_index_destination = 1.;
      height = destination_height - radioAbs(source_height);
    }

    auto const propagation_time =
        (1. + (integrated_source - integrated_destination) / height) * distance /
        SpeedOfLightMPerS;
    return {propagation_time, refractive_index_source, refractive_index_destination,
            distance, emit};
  }

  CORSIKA_HOST_DEVICE inline Vec3 transverseEndpoint(Vec3 emit, Vec3 beta) {
    return cross(emit, cross(emit, beta));
  }

  template <class AtomicOperations>
  CORSIKA_HOST_DEVICE inline bool checkedRadioAtomicAdd(long long* address,
                                                        long long increment) {
    auto const previous = AtomicOperations::add(address, increment);
    return !((increment > 0 && previous > SignedIntegerMaximum - increment) ||
             (increment < 0 && previous < SignedIntegerMinimum - increment));
  }

  template <class AtomicOperations>
  CORSIKA_HOST_DEVICE inline bool addRadioFixedPoint(long long* address,
                                                     double contribution, double scale) {
    auto const scaled = contribution * scale;
    if (!radioFinite(scaled) || radioAbs(scaled) >= SignedIntegerLimit) return false;
    return checkedRadioAtomicAdd<AtomicOperations>(address, radioRound(scaled));
  }

  template <class AtomicOperations, bool IsVectorPotential = false>
  CORSIKA_HOST_DEVICE inline void addSample(DeviceObserver const& observer,
                                            DeviceWaveforms const& waveforms,
                                            double time_s, Vec3 contribution,
                                            unsigned long long* contribution_counter,
                                            DeviceRadioCounters* counters) {
    // Match TimeDomainObserver's distinct receive overloads. ZHS potentials
    // need the full support of each stored bin, including the edge half-bins,
    // before differentiation. CoREAS instantaneous fields retain time gating.
    if constexpr (!IsVectorPotential) {
      if (time_s < observer.start_time_s ||
          time_s > observer.start_time_s + observer.duration_s)
        return;
    }
    auto const bin_value =
        observerNearestBin((time_s - observer.start_time_s) * observer.sample_rate_Hz);
    // Validate both bounds before the unsigned conversion (also rejects NaN
    // and infinities). No waveform allocation or output shape is changed.
    if (!(bin_value >= 0. && bin_value < observer.number_of_bins)) return;
    auto const bin = static_cast<std::uint64_t>(bin_value);
    if (bin >= observer.number_of_bins) return;
    auto const offset = observer.waveform_offset + bin;
    if (waveforms.fixed_x != nullptr) {
      auto const valid_x = addRadioFixedPoint<AtomicOperations>(
          waveforms.fixed_x + offset, contribution.x, observer.fixed_point_scale);
      auto const valid_y = addRadioFixedPoint<AtomicOperations>(
          waveforms.fixed_y + offset, contribution.y, observer.fixed_point_scale);
      auto const valid_z = addRadioFixedPoint<AtomicOperations>(
          waveforms.fixed_z + offset, contribution.z, observer.fixed_point_scale);
      if (!(valid_x && valid_y && valid_z)) {
        AtomicOperations::add(&counters->fixed_point_overflows, 1ULL);
        return;
      }
    } else {
      AtomicOperations::add(waveforms.floating_x + offset, contribution.x);
      AtomicOperations::add(waveforms.floating_y + offset, contribution.y);
      AtomicOperations::add(waveforms.floating_z + offset, contribution.z);
    }
    AtomicOperations::add(contribution_counter, 1ULL);
  }

  CORSIKA_HOST_DEVICE inline void separateSameBinEndpoints(double& start_time,
                                                           double& end_time,
                                                           double grid_resolution,
                                                           bool signed_order) {
    auto const start_bin =
        static_cast<long long>(observerNearestBin(start_time / grid_resolution));
    auto const end_bin =
        static_cast<long long>(observerNearestBin(end_time / grid_resolution));
    if (start_bin != end_bin) return;
    auto const start_fraction =
        start_time / grid_resolution - radioFloor(start_time / grid_resolution);
    auto const end_fraction =
        end_time / grid_resolution - radioFloor(end_time / grid_resolution);
    auto const forward = !signed_order || end_time >= start_time;
    if (forward) {
      if (start_fraction >= 0.5 && end_fraction >= 0.5)
        start_time -= grid_resolution;
      else if (start_fraction < 0.5 && end_fraction < 0.5)
        end_time += grid_resolution;
      else if (end_fraction >= 1. - start_fraction)
        end_time += grid_resolution;
      else
        start_time -= grid_resolution;
    } else {
      if (start_fraction >= 0.5 && end_fraction >= 0.5)
        end_time -= grid_resolution;
      else if (start_fraction < 0.5 && end_fraction < 0.5)
        start_time += grid_resolution;
      else if (start_fraction >= 1. - end_fraction)
        start_time += grid_resolution;
      else
        end_time -= grid_resolution;
    }
  }

  template <class AtomicOperations>
  CORSIKA_HOST_DEVICE inline void accumulateCoREAS(RadioTrackKinematics const& track,
                                                   DevicePropagation const& propagation,
                                                   DeviceObserver const& observer,
                                                   DeviceWaveforms const& waveforms,
                                                   DeviceRadioCounters* counters) {
    auto const path_start = propagate(propagation, track.start, observer);
    auto const path_end = propagate(propagation, track.end, observer);
    auto const pre_doppler =
        coReasDoppler(path_start.refractive_index_source, track.beta, path_start.emit);
    auto const post_doppler =
        coReasDoppler(path_end.refractive_index_source, track.beta, path_end.emit);
    auto start_receive = track.start_time_s + path_start.propagation_time_s;
    auto end_receive = track.end_time_s + path_end.propagation_time_s;

    if (path_start.refractive_index_destination > 1. &&
        (radioAbs(pre_doppler) < CoREASApproximationThreshold ||
         radioAbs(post_doppler) < CoREASApproximationThreshold)) {
      auto const midpoint = (track.start + track.end) * 0.5;
      auto const middle_time = (track.start_time_s + track.end_time_s) * 0.5;
      auto const path_middle = propagate(propagation, midpoint, observer);
      auto const middle_receive = middle_time + path_middle.propagation_time_s;
      auto const middle_doppler = coReasDoppler(path_middle.refractive_index_source,
                                                track.beta, path_middle.emit);
      auto field_start = transverseEndpoint(path_middle.emit, track.beta) *
                         (track.constant * observer.sample_rate_Hz /
                          (middle_doppler * path_middle.distance_m));
      auto field_end = field_start * -1.;
      auto delta_time = track.track_length_m / (SpeedOfLightMPerS * track.beta_module) *
                        radioAbs(middle_doppler);
      if (start_receive < end_receive) {
        start_receive = middle_receive - 0.5 * delta_time;
        end_receive = middle_receive + 0.5 * delta_time;
      } else {
        start_receive = middle_receive + 0.5 * delta_time;
        end_receive = middle_receive - 0.5 * delta_time;
      }
      auto const grid_resolution = 1. / observer.sample_rate_Hz;
      delta_time = end_receive - start_receive;
      if (radioAbs(delta_time) < grid_resolution) {
        auto const scale = radioAbs(delta_time / grid_resolution);
        field_start = field_start * scale;
        field_end = field_end * scale;
        separateSameBinEndpoints(start_receive, end_receive, grid_resolution, true);
      }
      addSample<AtomicOperations>(observer, waveforms, start_receive, field_start,
                                  &counters->coreas_contributions, counters);
      addSample<AtomicOperations>(observer, waveforms, end_receive, field_end,
                                  &counters->coreas_contributions, counters);
      return;
    }

    auto field_start = transverseEndpoint(path_start.emit, track.beta) *
                       (track.constant * observer.sample_rate_Hz /
                        (pre_doppler * path_start.distance_m));
    auto field_end = transverseEndpoint(path_end.emit, track.beta) *
                     (-track.constant * observer.sample_rate_Hz /
                      (post_doppler * path_end.distance_m));
    if (pre_doppler < 1.e-9 || post_doppler < 1.e-9) {
      auto const grid_resolution = 1. / observer.sample_rate_Hz;
      auto const delta_time = end_receive - start_receive;
      if (radioAbs(delta_time) < grid_resolution) {
        auto const scale = radioAbs(delta_time / grid_resolution);
        field_start = field_start * scale;
        field_end = field_end * scale;
        separateSameBinEndpoints(start_receive, end_receive, grid_resolution, false);
      }
    }
    addSample<AtomicOperations>(observer, waveforms, start_receive, field_start,
                                &counters->coreas_contributions, counters);
    addSample<AtomicOperations>(observer, waveforms, end_receive, field_end,
                                &counters->coreas_contributions, counters);
  }

  template <class AtomicOperations>
  CORSIKA_HOST_DEVICE inline void accumulateZhsSegment(
      Vec3 point1, Vec3 point2, double time1, double time2, Vec3 beta, double constant,
      DevicePropagation const& propagation, DeviceObserver const& observer,
      DeviceWaveforms const& waveforms, DeviceRadioCounters* counters, bool subdivided) {
    auto const midpoint = (point1 + point2) * 0.5;
    auto const path = propagate(propagation, midpoint, observer);
    auto const n_source = path.refractive_index_source;
    auto const beta_times_k = dot(beta, path.emit);
    auto const middle_time = (time1 + time2) * 0.5;
    auto detection_time1 =
        time1 + path.propagation_time_s - n_source * beta_times_k * (time1 - middle_time);
    auto detection_time2 =
        time2 + path.propagation_time_s - n_source * beta_times_k * (time2 - middle_time);
    auto sign = 1.;
    if (detection_time1 > detection_time2) {
      detection_time1 = time2 + path.propagation_time_s -
                        n_source * beta_times_k * (time2 - middle_time);
      detection_time2 = time1 + path.propagation_time_s -
                        n_source * beta_times_k * (time1 - middle_time);
      sign = -1.;
    }
    auto const start_bin = radioFloor(
        (detection_time1 - observer.start_time_s) * observer.sample_rate_Hz + 0.5);
    auto const end_bin = radioFloor(
        (detection_time2 - observer.start_time_s) * observer.sample_rate_Hz + 0.5);
    auto const beta_perpendicular = cross(path.emit, cross(beta, path.emit));
    auto const denominator = 1. - n_source * beta_times_k;

    if (start_bin == end_bin) {
      Vec3 potential{};
      if (radioAbs(denominator) > 1.e-15) {
        auto const fraction = radioAbs(detection_time2 * observer.sample_rate_Hz -
                                       detection_time1 * observer.sample_rate_Hz);
        potential = beta_perpendicular *
                    (sign * constant * fraction / (denominator * path.distance_m));
      } else {
        auto const fraction = (time2 - time1) * observer.sample_rate_Hz;
        potential = beta_perpendicular * (sign * constant * fraction / path.distance_m);
      }
      addSample<AtomicOperations, true>(observer, waveforms, detection_time2, potential,
                                        &counters->zhs_contributions, counters);
      return;
    }

    auto const number_of_bins = static_cast<int>(end_bin - start_bin);
    auto fraction =
        radioAbs(start_bin + 0.5 -
                 (detection_time1 - observer.start_time_s) * observer.sample_rate_Hz);
    auto potential = beta_perpendicular *
                     (sign * constant * fraction / (denominator * path.distance_m));
    addSample<AtomicOperations, true>(observer, waveforms, detection_time1, potential,
                                      &counters->zhs_contributions, counters);
    for (int index = 1; index < number_of_bins; ++index) {
      potential = beta_perpendicular *
                  ((subdivided ? 1. : sign) * constant / (denominator * path.distance_m));
      addSample<AtomicOperations, true>(
          observer, waveforms,
          detection_time1 + static_cast<double>(index) / observer.sample_rate_Hz,
          potential, &counters->zhs_contributions, counters);
    }
    fraction =
        radioAbs((detection_time2 - observer.start_time_s) * observer.sample_rate_Hz +
                 0.5 - end_bin);
    potential = beta_perpendicular *
                (sign * constant * fraction / (denominator * path.distance_m));
    addSample<AtomicOperations, true>(observer, waveforms, detection_time2, potential,
                                      &counters->zhs_contributions, counters);
  }

  template <class AtomicOperations>
  CORSIKA_HOST_DEVICE inline void accumulateZHS(RadioTrackKinematics const& track,
                                                DevicePropagation const& propagation,
                                                DeviceObserver const& observer,
                                                DeviceWaveforms const& waveforms,
                                                DeviceRadioCounters* counters) {
    auto const midpoint = (track.start + track.end) * 0.5;
    auto const middle_path = propagate(propagation, midpoint, observer);
    auto const u_times_k = dot(track.beta, middle_path.emit) / track.beta_module;
    auto const sin_theta_squared = 1. - u_times_k * u_times_k;
    auto const wavelength = SpeedOfLightMPerS / observer.sample_rate_Hz;
    auto const fraunhofer = sin_theta_squared * track.track_length_m *
                            track.track_length_m / middle_path.distance_m / wavelength *
                            2. * Pi;
    auto subtrack_divisor = 1.;
    auto number_of_subtracks = 1;
    if (fraunhofer > 1.) {
      // Preserve the released scalar beta2 semantics: the loop bound is the
      // ceil of this value, while step sizes use the unrounded double.
      subtrack_divisor = radioSqrt(fraunhofer) + 1.;
      number_of_subtracks = static_cast<int>(radioCeil(subtrack_divisor));
    }
    AtomicOperations::add(&counters->zhs_subtracks,
                          static_cast<unsigned long long>(number_of_subtracks));
    auto const spatial_step = track.displacement / subtrack_divisor;
    auto const time_step = track.duration_s / subtrack_divisor;
    auto const refinement = static_cast<int>(propagation.zhs_subtrack_refinement);
    auto const refined_spatial_step = spatial_step / static_cast<double>(refinement);
    auto const refined_time_step = time_step / static_cast<double>(refinement);
    auto point1 = track.start;
    auto time1 = track.start_time_s;
    for (int index = 0; index < number_of_subtracks; ++index) {
      for (int refined_index = 0; refined_index < refinement; ++refined_index) {
        auto const point2 = point1 + refined_spatial_step;
        auto const time2 = time1 + refined_time_step;
        accumulateZhsSegment<AtomicOperations>(
            point1, point2, time1, time2, track.beta, track.constant, propagation,
            observer, waveforms, counters, number_of_subtracks > 1 || refinement > 1);
        point1 = point2;
        time1 = time2;
      }
    }
    if (refinement > 1) {
      AtomicOperations::add(
          &counters->zhs_subtracks,
          static_cast<unsigned long long>(number_of_subtracks * (refinement - 1)));
    }
  }

  CORSIKA_HOST_DEVICE inline std::size_t diagnosticEnergyBin(double kinetic_energy_GeV) {
    constexpr double upper_edges[14]{1.e-3, 2.e-3, 5.e-3, 1.e-2, 2.e-2, 5.e-2, 1.e-1,
                                     2.e-1, 5.e-1, 1.,    2.,    5.,    10.,   100.};
    std::size_t index = 0;
    while (index < 14 && kinetic_energy_GeV > upper_edges[index]) ++index;
    return index;
  }

  template <class AtomicOperations>
  CORSIKA_HOST_DEVICE inline bool recordTrack(
      gpu::em::LeptonTransportRecord const& record, RadioTrackKinematics* output,
      DeviceRadioCounters* counters, bool collect_diagnostics) {
    RadioTrackKinematics track{};
    if (!makeRadioTrackKinematics(record, track)) {
      if (output != nullptr) *output = {};
      return false;
    }
    if (output != nullptr) *output = track;
    AtomicOperations::add(&counters->valid_tracks, 1ULL);
    if (!collect_diagnostics) return true;

    auto const length_m = track.track_length_m;
    auto const weight = record.start.weight;
    auto const kinetic_energy_GeV =
        record.start.energy_GeV - gpu::em::TransportElectronMassGeV;
    if (!radioFinite(length_m) || !(length_m > 0.) || !radioFinite(weight) ||
        weight < 0. || !radioFinite(kinetic_energy_GeV) || kinetic_energy_GeV < 0.)
      return true;

    auto const weighted_length_m = weight * length_m;
    AtomicOperations::add(&counters->weighted_segment_count, weight);
    AtomicOperations::add(&counters->track_length_m, length_m);
    AtomicOperations::add(&counters->weighted_track_length_m, weighted_length_m);
    AtomicOperations::add(&counters->energy_weighted_track_length_GeV_m,
                          weighted_length_m * kinetic_energy_GeV);
    AtomicOperations::maximum(&counters->maximum_segment_length_m, length_m);
    if (record.start.pid == static_cast<std::int32_t>(gpu::em::EmPid::Electron)) {
      AtomicOperations::add(&counters->electron_weighted_track_length_m,
                            weighted_length_m);
      AtomicOperations::add(&counters->signed_charge_weighted_track_length_m,
                            -weighted_length_m);
    } else {
      AtomicOperations::add(&counters->positron_weighted_track_length_m,
                            weighted_length_m);
      AtomicOperations::add(&counters->signed_charge_weighted_track_length_m,
                            weighted_length_m);
    }
    AtomicOperations::add(
        &counters->weighted_track_length_by_kinetic_energy_m[diagnosticEnergyBin(
            kinetic_energy_GeV)],
        weighted_length_m);

    auto direction_dot = 0.;
    double direction_delta[3]{};
    for (int axis = 0; axis < 3; ++axis) {
      auto const pre = record.start.direction[axis];
      auto const post = record.end.direction[axis];
      direction_dot += pre * post;
      direction_delta[axis] = post - pre;
    }
    auto const direction_change_rad =
        radioAcos(radioMin(1., radioMax(-1., direction_dot)));
    auto const time_residual_s = track.duration_s - length_m / SpeedOfLightMPerS;
    AtomicOperations::add(&counters->weighted_direction_change_rad,
                          weight * direction_change_rad);
    AtomicOperations::add(&counters->weighted_direction_change_squared_rad2,
                          weight * direction_change_rad * direction_change_rad);
    AtomicOperations::add(&counters->weighted_beta_deficit_track_length_m,
                          weighted_length_m * (1. - track.beta_module));
    AtomicOperations::add(&counters->weighted_time_residual_s, weight * time_residual_s);
    AtomicOperations::maximum(&counters->maximum_direction_change_rad,
                              direction_change_rad);
    auto const charge_sign =
        record.start.pid == static_cast<std::int32_t>(gpu::em::EmPid::Electron) ? -1.
                                                                                : 1.;
    for (int axis = 0; axis < 3; ++axis)
      AtomicOperations::add(&counters->signed_charge_weighted_direction_change[axis],
                            charge_sign * weight * direction_delta[axis]);
    return true;
  }

  struct KokkosRadioAtomicOperations {
    KOKKOS_INLINE_FUNCTION static long long add(long long* address, long long value) {
      // Radio fixed-point waveforms execute this fetch-add billions of times.
      // Kokkos/desul implements the returning 64-bit overload with a CAS loop
      // on CUDA, whereas the production native-CUDA path emits one hardware
      // ATOMG.ADD.64.  Use the backend intrinsic in device compilation and
      // retain Kokkos' portable implementation for OpenMP.  Two's-complement
      // modular addition has the same bit result for signed and unsigned
      // storage, and the caller performs its existing overflow check on the
      // returned bits.
      auto* const storage = reinterpret_cast<unsigned long long*>(address);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
      auto const previous = atomicAdd(storage, static_cast<unsigned long long>(value));
#else
      auto const previous =
          Kokkos::atomic_fetch_add(storage, static_cast<unsigned long long>(value));
#endif
      return static_cast<long long>(previous);
    }

    KOKKOS_INLINE_FUNCTION static unsigned long long add(unsigned long long* address,
                                                         unsigned long long value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
      return atomicAdd(address, value);
#else
      return Kokkos::atomic_fetch_add(address, value);
#endif
    }

    KOKKOS_INLINE_FUNCTION static double add(double* address, double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
      return atomicAdd(address, value);
#else
      return Kokkos::atomic_fetch_add(address, value);
#endif
    }

    KOKKOS_INLINE_FUNCTION static void maximum(double* address, double value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
      // Diagnostic maxima are finite and non-negative, so IEEE-754 bit order
      // is monotonic and matches the native CUDA implementation.
      auto* const bits = reinterpret_cast<unsigned long long*>(address);
      atomicMax(bits, __double_as_longlong(value));
#else
      Kokkos::atomic_max(address, value);
#endif
    }
  };
} // namespace radio_reference
