#pragma once
#include <vector>

namespace grain::geo {

constexpr double kMinRelativePermeability = 1e-4;

struct HydraulicModel {
  enum class Kind { Saturated, VanGenuchten, LinearisedVanGenuchten, Gardner, Table };
  Kind kind = Kind::Saturated;
  double S_sat = 1.0, S_res = 0.0;
  double g_a = 0, g_n = 0, g_l = 0.5;
  double h_ps = 0, h_pk = 0;
  double alpha_G = 0;
  std::vector<double> table_psi;
  std::vector<double> table_S, table_k_rel;
};

struct HydraulicState {
  double S = 1;
  double dS_dpw = 0;
  double k_rel = 1;
};

void validate(const HydraulicModel& m);

HydraulicState hydraulic_state(const HydraulicModel& m, double p_w, double gamma_w);

HydraulicModel linearised_from_van_genuchten(const HydraulicModel& van_genuchten);

}
