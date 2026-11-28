/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once
#include <fstream>
#include <stdexcept>

namespace corsika::kokkos::application {

  inline AtmosphereConfigWriter::AtmosphereConfigWriter(
      std::string const& name, AtmosphereId id, double n0,
      MassDensityType referenceDensity, bool overridden,
      std::shared_ptr<RefractiveIndexTable const> table)
      : table_(std::move(table)) {
    config_["model"] = name;
    if (table_) {
      config_["refractivity_model"] = "independent tabulated refractivity (no GD)";
      config_["refractivity_file"] = table_->getPath().string();
      config_["refractivity_input_copy"] = "refractivity.dat";
      config_["sea_level_refractive_index"] = table_->getRefractiveIndex(0.);
      config_["refractivity_grid_spacing_m"] = 1.;
      config_["refractivity_max_height_m_asl"] = table_->getMaximumHeightM();
      config_["refractivity_geometry"] = "spherical height above mean Earth radius";
      config_["refractivity_interpolation"] =
          "log(n-1) to 1m grid; linear n within each metre";
    } else {
      config_["sea_level_refractive_index"] = n0;
      config_["refractivity_model"] = "Gladstone-Dale with common sea-level density";
      config_["reference_density_kg_m3"] = referenceDensity / (1_kg / cube(1_m));
      config_["refractive_index_overridden"] = overridden;
    }
    auto const& layers = atmosphereParameterList[static_cast<uint8_t>(id)];
    for (auto const& layer : layers) {
      YAML::Node entry;
      entry["upper_altitude_m_asl"] = layer.altitude / 1_m;
      entry["b_g_cm2"] = layer.offset / (1_g / square(1_cm));
      entry["c_cm"] = layer.scaleHeight / 1_cm;
      config_["layers"].push_back(entry);
    }
  }

  inline void AtmosphereConfigWriter::startOfLibrary(
      boost::filesystem::path const& directory) {
    if (table_) {
      std::ofstream file((directory / "refractivity.dat").string());
      file << table_->getSourceText();
      file.close();
      if (!file) throw std::runtime_error("Cannot archive the loaded refractivity table");
    }
    setInit(true);
  }

} // namespace corsika::kokkos::application
