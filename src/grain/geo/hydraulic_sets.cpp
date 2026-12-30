#include "grain/geo/hydraulic_sets.h"

#include <algorithm>
#include <string>

#include "grain/core.h"

namespace grain::geo {
namespace {

using Series = HydraulicSet::Series;
using Horizon = HydraulicSet::Horizon;

constexpr double kCentimetresPerMetre = 100;
constexpr double kSecondsPerDay = 86400;

const std::vector<HydraulicSet>& usda() {
  static const std::vector<HydraulicSet> all{
      {Series::Usda, Horizon::Any, "sand", "sable", 0.045, 0.43, 0.145, 2.68, 0.5, 712.8},
      {Series::Usda, Horizon::Any, "loamy_sand", "sable limoneux", 0.057, 0.41, 0.124, 2.28, 0.5, 350.2},
      {Series::Usda, Horizon::Any, "sandy_loam", "limon sableux", 0.065, 0.41, 0.075, 1.89, 0.5, 106.1},
      {Series::Usda, Horizon::Any, "loam", "limon", 0.078, 0.43, 0.036, 1.56, 0.5, 24.96},
      {Series::Usda, Horizon::Any, "silt", "silt", 0.034, 0.46, 0.016, 1.37, 0.5, 6.0},
      {Series::Usda, Horizon::Any, "silt_loam", "limon silteux", 0.067, 0.45, 0.02, 1.41, 0.5, 10.8},
      {Series::Usda, Horizon::Any, "sandy_clay_loam", "limon argilo-sableux", 0.1, 0.39, 0.059, 1.48, 0.5, 31.44},
      {Series::Usda, Horizon::Any, "clay_loam", "limon argileux", 0.095, 0.41, 0.019, 1.31, 0.5, 6.24},
      {Series::Usda, Horizon::Any, "silty_clay_loam", "limon argilo-silteux", 0.089, 0.43, 0.01, 1.23, 0.5, 1.68},
      {Series::Usda, Horizon::Any, "sandy_clay", "argile sableuse", 0.1, 0.38, 0.027, 1.23, 0.5, 2.88},
      {Series::Usda, Horizon::Any, "silty_clay", "argile silteuse", 0.07, 0.36, 0.005, 1.09, 0.5, 0.48},
      {Series::Usda, Horizon::Any, "clay", "argile", 0.068, 0.38, 0.008, 1.09, 0.5, 4.8}};
  return all;
}

const std::vector<HydraulicSet>& hypres() {
  static const std::vector<HydraulicSet> all{
      {Series::Hypres, Horizon::Topsoil, "coarse_topsoil", "grossier", 0.025, 0.403, 0.0383, 1.3774, 1.25, 60.0},
      {Series::Hypres, Horizon::Topsoil, "medium_topsoil", "moyen", 0.01, 0.439, 0.0314, 1.1804, -2.3421, 12.061},
      {Series::Hypres, Horizon::Topsoil, "medium_fine_topsoil", "moyennement fin", 0.01, 0.43, 0.0083, 1.2539, -0.5884, 2.272},
      {Series::Hypres, Horizon::Topsoil, "fine_topsoil", "fin", 0.01, 0.52, 0.0367, 1.1012, -1.9772, 24.8},
      {Series::Hypres, Horizon::Topsoil, "very_fine_topsoil", "très fin", 0.01, 0.614, 0.0265, 1.1033, 2.5, 15.0},
      {Series::Hypres, Horizon::Subsoil, "coarse_subsoil", "grossier", 0.025, 0.366, 0.043, 1.5206, 1.25, 70.0},
      {Series::Hypres, Horizon::Subsoil, "medium_subsoil", "moyen", 0.01, 0.392, 0.0249, 1.1689, -0.7437, 10.755},
      {Series::Hypres, Horizon::Subsoil, "medium_fine_subsoil", "moyennement fin", 0.01, 0.412, 0.0082, 1.2179, 0.5, 4.0},
      {Series::Hypres, Horizon::Subsoil, "fine_subsoil", "fin", 0.01, 0.481, 0.0198, 1.0861, -3.7124, 8.5},
      {Series::Hypres, Horizon::Subsoil, "very_fine_subsoil", "très fin", 0.01, 0.538, 0.0168, 1.073, 0.0001, 8.235},
      {Series::Hypres, Horizon::Any, "organic", "organique", 0.01, 0.766, 0.013, 1.2039, 0.4, 8.0}};
  return all;
}

const std::vector<HydraulicSet>& staring() {
  static const std::vector<HydraulicSet> all{
      {Series::Staring, Horizon::Topsoil, "B01", "sable fin, moins de 10 % de fines", 0.02, 0.427, 0.0217, 1.735, 0.981, 31.23},
      {Series::Staring, Horizon::Topsoil, "B02", "sable fin, 10 à 18 % de fines", 0.02, 0.434, 0.0216, 1.349, 7.202, 83.24},
      {Series::Staring, Horizon::Topsoil, "B03", "sable fin, 18 à 33 % de fines", 0.02, 0.443, 0.0150, 1.505, 0.139, 19.08},
      {Series::Staring, Horizon::Topsoil, "B04", "sable fin, 33 à 50 % de fines", 0.02, 0.462, 0.0149, 1.397, 0.295, 34.88},
      {Series::Staring, Horizon::Topsoil, "B05", "sable grossier", 0.01, 0.381, 0.0428, 1.808, 0.024, 63.65},
      {Series::Staring, Horizon::Topsoil, "B06", "argile à blocaux", 0.01, 0.385, 0.0209, 1.242, -1.200, 104.10},
      {Series::Staring, Horizon::Topsoil, "B07", "argile sableuse, 8 à 12 % d'argile", 0, 0.401, 0.0183, 1.248, 0.952, 14.58},
      {Series::Staring, Horizon::Topsoil, "B08", "argile sableuse, 12 à 18 % d'argile", 0.01, 0.433, 0.0105, 1.278, -1.919, 3.00},
      {Series::Staring, Horizon::Topsoil, "B09", "argile sableuse, 18 à 25 % d'argile", 0, 0.430, 0.0070, 1.267, -2.387, 1.75},
      {Series::Staring, Horizon::Topsoil, "B10", "argile, 25 à 35 % d'argile", 0.01, 0.448, 0.0128, 1.135, 4.581, 3.83},
      {Series::Staring, Horizon::Topsoil, "B11", "argile, 35 à 50 % d'argile", 0.01, 0.591, 0.0216, 1.107, -5.549, 6.31},
      {Series::Staring, Horizon::Topsoil, "B12", "argile, plus de 50 % d'argile", 0.01, 0.530, 0.0166, 1.091, -4.494, 2.25},
      {Series::Staring, Horizon::Topsoil, "B13", "limon, 50 à 85 % de fines", 0.01, 0.416, 0.0084, 1.437, -1.357, 29.83},
      {Series::Staring, Horizon::Topsoil, "B14", "limon, plus de 85 % de fines", 0.01, 0.417, 0.0054, 1.302, -0.335, 0.90},
      {Series::Staring, Horizon::Topsoil, "B15", "sable tourbeux", 0.01, 0.528, 0.0237, 1.282, -1.478, 87.45},
      {Series::Staring, Horizon::Topsoil, "B16", "tourbe sableuse et tourbe", 0.01, 0.786, 0.0211, 1.279, -1.221, 12.36},
      {Series::Staring, Horizon::Topsoil, "B17", "argile tourbeuse", 0, 0.719, 0.0191, 1.137, 0.000, 4.48},
      {Series::Staring, Horizon::Topsoil, "B18", "tourbe argileuse", 0, 0.765, 0.0205, 1.151, 0.000, 13.14},
      {Series::Staring, Horizon::Subsoil, "O01", "sable fin, moins de 10 % de fines", 0.01, 0.366, 0.0160, 2.163, 2.868, 22.32},
      {Series::Staring, Horizon::Subsoil, "O02", "sable fin, 10 à 18 % de fines", 0.02, 0.387, 0.0161, 1.524, 2.440, 22.76},
      {Series::Staring, Horizon::Subsoil, "O03", "sable fin, 18 à 33 % de fines", 0.01, 0.340, 0.0172, 1.703, 0.000, 12.37},
      {Series::Staring, Horizon::Subsoil, "O04", "sable fin, 33 à 50 % de fines", 0.01, 0.364, 0.0136, 1.488, 2.179, 25.81},
      {Series::Staring, Horizon::Subsoil, "O05", "sable grossier", 0.01, 0.337, 0.0303, 2.888, 0.074, 17.42},
      {Series::Staring, Horizon::Subsoil, "O06", "argile à blocaux", 0.01, 0.333, 0.0160, 1.289, -1.010, 32.83},
      {Series::Staring, Horizon::Subsoil, "O07", "limon de ruisseau, 33 à 50 % de fines", 0.01, 0.513, 0.0120, 1.153, -2.013, 37.55},
      {Series::Staring, Horizon::Subsoil, "O08", "argile sableuse, 8 à 12 % d'argile", 0, 0.454, 0.0113, 1.346, -0.904, 8.64},
      {Series::Staring, Horizon::Subsoil, "O09", "argile sableuse, 12 à 18 % d'argile", 0, 0.458, 0.0097, 1.376, -1.013, 3.77},
      {Series::Staring, Horizon::Subsoil, "O10", "argile sableuse, 18 à 25 % d'argile", 0.01, 0.472, 0.0100, 1.246, -0.793, 2.30},
      {Series::Staring, Horizon::Subsoil, "O11", "argile, 25 à 35 % d'argile", 0, 0.444, 0.0143, 1.126, 2.357, 2.12},
      {Series::Staring, Horizon::Subsoil, "O12", "argile, 35 à 50 % d'argile", 0.01, 0.561, 0.0088, 1.158, -3.172, 1.08},
      {Series::Staring, Horizon::Subsoil, "O13", "argile, plus de 50 % d'argile", 0.01, 0.573, 0.0279, 1.080, -6.091, 9.69},
      {Series::Staring, Horizon::Subsoil, "O14", "limon, 50 à 85 % de fines", 0.01, 0.394, 0.0033, 1.617, 0.514, 2.50},
      {Series::Staring, Horizon::Subsoil, "O15", "limon, plus de 85 % de fines", 0.01, 0.410, 0.0078, 1.287, 0.000, 2.79},
      {Series::Staring, Horizon::Subsoil, "O16", "tourbe oligotrophe", 0, 0.889, 0.0097, 1.364, -0.665, 1.46},
      {Series::Staring, Horizon::Subsoil, "O17", "tourbe mésotrophe et eutrophe", 0.01, 0.849, 0.0119, 1.272, -1.249, 3.40},
      {Series::Staring, Horizon::Subsoil, "O18", "couche intermédiaire tourbeuse", 0.01, 0.580, 0.0127, 1.316, -0.786, 35.95}};
  return all;
}

}

const std::vector<HydraulicSet>& hydraulic_sets(Series series) {
  switch (series) {
    case Series::Usda: return usda();
    case Series::Hypres: return hypres();
    case Series::Staring: return staring();
  }
  throw Error("classification hydraulique inconnue");
}

const HydraulicSet& hydraulic_set(Series series, std::string_view key) {
  const std::vector<HydraulicSet>& all = hydraulic_sets(series);
  const auto found = std::find_if(all.begin(), all.end(), [&](const HydraulicSet& s) { return s.key == key; });
  if (found != all.end()) return *found;
  std::string known;
  for (const HydraulicSet& s : all) known += (known.empty() ? "" : ", ") + std::string(s.key);
  throw Error("classe de sol « " + std::string(key) + " » inconnue ; classes : " + known);
}

HydraulicModel hydraulic_model(const HydraulicSet& set) {
  HydraulicModel m;
  m.kind = HydraulicModel::Kind::VanGenuchten;
  m.S_sat = 1, m.S_res = set.theta_r / set.theta_s;
  m.g_a = set.alpha * kCentimetresPerMetre, m.g_n = set.n, m.g_l = set.l;
  return m;
}

double saturated_permeability(const HydraulicSet& set) { return set.K_s / kCentimetresPerMetre / kSecondsPerDay; }

}
