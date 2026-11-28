/*
 * (c) Copyright 2026 CORSIKA Project, corsika-project@lists.kit.edu
 *
 * This software is distributed under the terms of the 3-clause BSD license.
 * See file LICENSE for a full version of the license.
 */
#pragma once

#include <cstdint>

namespace corsika::radio {

  /** Lookup policy for a tabulated refractivity profile. */
  enum class RefractivityInterpolation : std::uint8_t { Nearest = 0, Linear = 1 };

  /** Radio propagation algorithm selected by an application. */
  enum class PropagationMode : std::uint8_t { Flat = 0, Numerical = 1, Curved = 2 };

} // namespace corsika::radio
