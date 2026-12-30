#pragma once
#include <string_view>
#include <vector>

#include "grain/geo/hydraulic.h"

namespace grain::geo {

struct HydraulicSet {
  enum class Series { Usda, Hypres, Staring };
  enum class Horizon { Any, Topsoil, Subsoil };
  Series series;
  Horizon horizon;
  std::string_view key;
  std::string_view name;
  double theta_r, theta_s;
  double alpha, n, l;
  double K_s;
};

const std::vector<HydraulicSet>& hydraulic_sets(HydraulicSet::Series series);
const HydraulicSet& hydraulic_set(HydraulicSet::Series series, std::string_view key);

HydraulicModel hydraulic_model(const HydraulicSet& set);
double saturated_permeability(const HydraulicSet& set);

}
