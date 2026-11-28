/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <cmath>
#include <stdexcept>

namespace corsika {

  template <typename T>
  template <typename... Args>
  inline LinearTabulatedRefractiveIndex<T>::LinearTabulatedRefractiveIndex(
      std::shared_ptr<RefractiveIndexTable const> table, Point const& center,
      LengthType seaLevelRadius, Args&&... args)
      : T(std::forward<Args>(args)...)
      , table_(std::move(table))
      , center_(center)
      , seaLevelRadius_(seaLevelRadius) {
    if (!table_ || !center_.getCoordinateSystem() ||
        !std::isfinite(seaLevelRadius_ / 1_m) || !(seaLevelRadius_ > 0_m))
      throw std::invalid_argument(
          "Tabulated refractivity requires a table and valid spherical geometry");
  }

  template <typename T>
  inline double LinearTabulatedRefractiveIndex<T>::getRefractiveIndex(
      Point const& point) const {
    return table_->getRefractiveIndex(((point - center_).getNorm() - seaLevelRadius_) /
                                      1_m);
  }

  template <typename T>
  inline RefractivityModelParameters
  LinearTabulatedRefractiveIndex<T>::exportRefractivity() const {
    RefractivityModelParameters result{RefractivityModelParameters::Kind::Tabulated, 0.,
                                       InverseMassDensityType::zero()};
    result.table_ = table_;
    result.tableCenter_ = center_;
    result.tableSeaLevelRadius_ = seaLevelRadius_;
    return result;
  }

} // namespace corsika
