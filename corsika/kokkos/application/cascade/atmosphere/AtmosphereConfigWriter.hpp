/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <corsika/media/CORSIKA7Atmospheres.hpp>
#include <corsika/media/RefractiveIndexTable.hpp>
#include <corsika/output/BaseOutput.hpp>

#include <string>
#include <memory>

namespace corsika::kokkos::application {

  /** Records the resolved atmosphere for every library, including worker reuse. */
  class AtmosphereConfigWriter : public BaseOutput {
  public:
    AtmosphereConfigWriter(std::string const& name, AtmosphereId id, double n0,
                           MassDensityType referenceDensity, bool overridden,
                           std::shared_ptr<RefractiveIndexTable const> table = {});

    YAML::Node getConfig() const override { return YAML::Clone(config_); }
    void startOfLibrary(boost::filesystem::path const& directory) override;
    void endOfShower(unsigned int) override {}
    void endOfLibrary() override { setInit(false); }

  private:
    YAML::Node config_;
    std::shared_ptr<RefractiveIndexTable const> const table_;
  };

} // namespace corsika::kokkos::application

#include <corsika/detail/kokkos/application/cascade/atmosphere/AtmosphereConfigWriter.inl>
