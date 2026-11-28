/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace corsika {

  /**
   * Immutable refractive indices on a one-metre grid starting at sea level.
   *
   * Reads the official C8 four-column atmosphere format: height in km, density
   * in g/cm^3, vertical depth in g/cm^2, and n-1 (not n or 10^6(n-1)). Density
   * and depth are parsed but do not determine the refractive index. Blank lines
   * and # comments are allowed. Heights are sorted and duplicates rejected.
   *
   * As in upstream LinearTabulatedRefractiveIndex, log(n-1) is interpolated
   * onto the metre grid, then n is linearly interpolated within each metre.
   * This backport includes the final grid point and rejects tables starting
   * above sea level, nonpositive refractivities and noninteger top heights.
   * Queries outside the file range throw; no hidden GD extrapolation is used.
   */
  class RefractiveIndexTable {
  public:
    explicit RefractiveIndexTable(std::filesystem::path const& path);

    double getRefractiveIndex(double heightM) const;
    double getMaximumHeightM() const { return indices_.size() - 1.; }
    std::vector<double> const& getIndices() const { return indices_; }
    std::filesystem::path const& getPath() const { return path_; }
    std::string const& getSourceText() const { return sourceText_; }

  private:
    std::filesystem::path const path_;
    std::string sourceText_;
    std::vector<double> indices_;
  };

} // namespace corsika

#include <corsika/detail/media/RefractiveIndexTable.inl>
