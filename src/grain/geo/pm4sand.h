#pragma once
#include <optional>

#include "grain/core.h"
#include "grain/geo/pm4_law.h"

namespace grain::geo {

struct Pm4SandParameters {
  double D_R = 0;
  double G_0 = 0;
  double h_p0 = 0;
  double p_A = 101.3e3;
  std::optional<double> h_0;
  double e_max = 0.8, e_min = 0.5;
  double n_b = 0.5, n_d = 0.1;
  std::optional<double> A_d0;
  std::optional<double> z_max;
  double c_z = 250;
  std::optional<double> C_eps;
  double phi_cv = 33 * kPi / 180;
  double nu = 0.3;
  double C_GD = 2;
  std::optional<double> C_DR;
  std::optional<double> C_Kaf;
  double Q = 10, R = 1.5;
  double m = 0.01;
  double C_D = 0.1;
};

using Pm4SandState = Pm4State;
using Pm4SandStatus = Pm4Status;
using Pm4SandUpdate = Pm4Update;

double pm4sand_modulus_ratio(const Pm4SandParameters& p);
double pm4sand_strain_accumulation(const Pm4SandParameters& p);
double pm4sand_rotated_dilatancy(const Pm4SandParameters& p);
double pm4sand_static_shear(const Pm4SandParameters& p);

void validate_pm4sand(const Pm4SandParameters& p);

double pm4sand_relative_state(const Pm4SandParameters& p, double pressure, double D_R);
double pm4sand_bounding_ratio(const Pm4SandParameters& p, double xi_R);
double pm4sand_dilatancy_ratio(const Pm4SandParameters& p, double xi_R);

Pm4SandState pm4sand_initial_state(const Pm4SandParameters& p, const Stress4& sigma);

Tangent4 pm4sand_elastic_tangent(const Pm4SandParameters& par, const Stress4& sigma, const Pm4SandState& state);
double pm4sand_stress_level(const Pm4SandParameters& par, const Stress4& sigma);
double pm4sand_shear_modulus(const Pm4SandParameters& p, const Stress4& sigma, const Pm4SandState& state);

Pm4SandUpdate pm4sand_update(const Pm4SandParameters& p, const Stress4& sigma_n, const Pm4SandState& state,
                             const Strain4& d_eps);

}
