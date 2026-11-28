/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */

#pragma once

#include <corsika/media/CORSIKA7Atmospheres.hpp>
#include <corsika/media/GladstoneDaleRefractiveIndex.hpp>
#include <corsika/media/IMagneticFieldModel.hpp>
#include <corsika/media/IMediumPropertyModel.hpp>
#include <corsika/media/MediumPropertyModel.hpp>
#include <corsika/media/UniformMagneticField.hpp>
#include <corsika/framework/geometry/StraightTrajectory.hpp>
#include <algorithm>

namespace atmosphere_test {
  using namespace corsika;
  using interface_type =
      IRefractiveIndexModel<IMediumPropertyModel<IMagneticFieldModel<IMediumModel>>>;
  using environment_type = Environment<interface_type>;
  template <typename T>
  using extras =
      GladstoneDaleRefractiveIndex<MediumPropertyModel<UniformMagneticField<T>>>;

  inline Point point(CoordinateSystemPtr const& frame, double heightM) {
    return Point(frame, 0_m, 0_m, constants::EarthRadius::Mean + heightM * 1_m);
  }

  inline StraightTrajectory track(Point const& start, double lengthM) {
    auto const frame = start.getCoordinateSystem();
    return StraightTrajectory(
        Line(start, VelocityVector(frame, 0_m / second, 0_m / second, 1_m / second)),
        lengthM * 1_s);
  }

  // Integrate the actual native model in each sphere up to the model top.
  inline double column_depth(environment_type const& environment,
                             CoordinateSystemPtr const& frame, AtmosphereId id,
                             double heightM) {
    double depth = 0.;
    auto const& layers = atmosphereParameterList[static_cast<unsigned>(id)];
    double lower = 0.;
    for (auto const& layer : layers) {
      double const upper = layer.altitude / 1_m;
      double const start = std::max(heightM, lower);
      if (start < upper) {
        auto const middle = point(frame, .5 * (start + upper));
        auto const& model =
            environment.getUniverse()->getContainingNode(middle)->getModelProperties();
        depth += model.getIntegratedGrammage(track(point(frame, start), upper - start)) /
                 (1_g / square(1_cm));
      }
      lower = upper;
    }
    return depth;
  }
} // namespace atmosphere_test
