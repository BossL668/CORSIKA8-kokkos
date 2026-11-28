/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <corsika/media/IRefractiveIndexModel.hpp>
#include <corsika/media/IRefractivityModelExport.hpp>
#include <corsika/media/RefractiveIndexTable.hpp>
#include <memory>

namespace corsika {

  /**
   * Independent tabulated refractivity for a spherical atmosphere.
   *
   * Adapts the upstream C8 four-column reader and metre interpolation to this
   * branch's medium mixin and exact Kokkos exporter. All density layers share
   * the same immutable table. Height is distance(point, center)-seaLevelRadius,
   * independently of each layer's density formula or GD reference density.
   */
  template <typename T>
  class LinearTabulatedRefractiveIndex : public T, public IRefractivityModelExport {
  public:
    template <typename... Args>
    LinearTabulatedRefractiveIndex(std::shared_ptr<RefractiveIndexTable const> table,
                                   Point const& center, LengthType seaLevelRadius,
                                   Args&&... args);

    double getRefractiveIndex(Point const& point) const override;
    [[nodiscard]] RefractivityModelParameters exportRefractivity() const override;

  private:
    std::shared_ptr<RefractiveIndexTable const> const table_;
    Point const center_;
    LengthType const seaLevelRadius_;
  };

} // namespace corsika

#include <corsika/detail/media/LinearTabulatedRefractiveIndex.inl>
