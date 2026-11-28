/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace corsika {

  inline RefractiveIndexTable::RefractiveIndexTable(std::filesystem::path const& path)
      : path_(std::filesystem::absolute(path)) {
    std::ifstream file(path_);
    if (!file)
      throw std::runtime_error("Cannot open refractivity table: " + path_.string());
    sourceText_.assign(std::istreambuf_iterator<char>(file), {});
    struct Row {
      double heightM;
      double refractivity;
    };
    std::vector<Row> rows;
    std::istringstream input(sourceText_);
    std::string line;
    std::size_t lineNumber = 0;
    while (std::getline(input, line)) {
      ++lineNumber;
      line.erase(line.find('#') == std::string::npos ? line.size() : line.find('#'));
      if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
      std::istringstream values(line);
      double altitude, density, depth, refractivity;
      std::string extra;
      if (!(values >> altitude >> density >> depth >> refractivity) ||
          (values >> extra) || !std::isfinite(altitude) || !std::isfinite(density) ||
          !std::isfinite(depth) || !std::isfinite(refractivity) || altitude < 0. ||
          density < 0. || depth < 0. || !(refractivity > 0.) || !(refractivity < 1.)) {
        throw std::invalid_argument(
            "Invalid refractivity table row " + std::to_string(lineNumber) +
            "; expected height_km density_g_cm3 depth_g_cm2 n_minus_1");
      }
      rows.push_back({altitude * 1000., refractivity});
    }
    if (rows.size() < 2)
      throw std::invalid_argument("Refractivity table needs two or more rows");
    std::sort(rows.begin(), rows.end(),
              [](auto const& a, auto const& b) { return a.heightM < b.heightM; });
    for (std::size_t index = 1; index < rows.size(); ++index) {
      if (!(rows[index].heightM > rows[index - 1].heightM))
        throw std::invalid_argument("Duplicate height in refractivity table");
    }
    double const maximum = rows.back().heightM;
    if (rows.front().heightM != 0. || !std::isfinite(maximum) || maximum < 1. ||
        maximum > 1000000. || std::abs(maximum - std::round(maximum)) > 1.e-7) {
      throw std::invalid_argument(
          "Refractivity table must cover 0 to an integer height in [1, 1000000] metres");
    }
    indices_.resize(static_cast<std::size_t>(std::llround(maximum)) + 1);
    std::size_t upper = 1;
    for (std::size_t height = 0; height < indices_.size(); ++height) {
      while (upper + 1 < rows.size() && height > rows[upper].heightM) ++upper;
      auto const& first = rows[upper - 1];
      auto const& second = rows[upper];
      double const fraction = (height - first.heightM) / (second.heightM - first.heightM);
      indices_[height] = 1. + std::exp(std::log(first.refractivity) +
                                       fraction * (std::log(second.refractivity) -
                                                   std::log(first.refractivity)));
    }
  }

  inline double RefractiveIndexTable::getRefractiveIndex(double heightM) const {
    if (!std::isfinite(heightM) || heightM < 0. || heightM > getMaximumHeightM())
      throw std::out_of_range("Height outside refractivity table");
    auto const lower = static_cast<std::size_t>(std::floor(heightM));
    auto const upper = std::min(lower + 1, indices_.size() - 1);
    return indices_[lower] + (heightM - lower) * (indices_[upper] - indices_[lower]);
  }

} // namespace corsika
