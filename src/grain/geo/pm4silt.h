#pragma once
#include <optional>

#include "grain/core.h"
#include "grain/geo/pm4_law.h"

namespace grain::geo {

struct Pm4SiltParameters {
  std::optional<double> s_u;
  std::optional<double> s_u_ratio;
  double G_0 = 0;
  double h_p0 = 0;
  double F_su = 1;
  double p_A = 101.3e3;
  double n_G = 0.75;
  double h_0 = 0.5;
  double e_0 = 0.9;
  double lambda = 0.06;
  double phi_cv = 32 * kPi / 180;
  double n_b_wet = 0.8, n_b_dry = 0.5, n_d = 0.3;
  double A_d0 = 0.8;
  std::optional<double> r_u_max;
  std::optional<double> z_max;
  double c_z = 100;
  std::optional<double> C_eps;
  double C_GD = 3;
  double C_Kaf = 4;
  double nu = 0.3;
  double m = 0.01;
};

using Pm4SiltState = Pm4State;
using Pm4SiltStatus = Pm4Status;
using Pm4SiltUpdate = Pm4Update;

void validate_pm4silt(const Pm4SiltParameters& p);

double pm4silt_strength(const Pm4SiltParameters& p, const Stress4& sigma);
double pm4silt_bounding_ratio(const Pm4SiltParameters& p, double x);
double pm4silt_dilatancy_ratio(const Pm4SiltParameters& p, double x);

Pm4SiltState pm4silt_initial_state(const Pm4SiltParameters& p, const Stress4& sigma);
Tangent4 pm4silt_elastic_tangent(const Pm4SiltParameters& p, const Stress4& sigma, const Pm4SiltState& state);
double pm4silt_stress_level(const Pm4SiltParameters& p, const Stress4& sigma, const Pm4SiltState& state);
double pm4silt_shear_modulus(const Pm4SiltParameters& p, const Stress4& sigma, const Pm4SiltState& state);

Pm4SiltUpdate pm4silt_update(const Pm4SiltParameters& p, const Stress4& sigma_n, const Pm4SiltState& state,
                             const Strain4& d_eps);

}
