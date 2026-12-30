#pragma once
#include <string>

#include "grain/geo/principal_space.h"

namespace grain::geo {

struct SanisandMsParameters {
  double G_0 = 0;
  double nu = 0.05;
  double M = 1.25;
  double c = 0.712;
  double lambda_c = 0, e_0 = 0, xi = 0.7;
  double m = 0.01;
  double h_0 = 0, c_h = 0, n_b = 0;
  double A_0 = 0, n_d = 0;
  double mu_0 = 0;
  double zeta = 5e-4;
  double beta = 0;
  double e_in = 0;
  double p_atm = 101.3e3;
};

using Deviator4 = Eigen::Vector4d;

struct SanisandMsState {
  bool initialised = false;
  double e = 0;
  Deviator4 alpha = Deviator4::Zero();
  Deviator4 r_in = Deviator4::Zero();
  Deviator4 alpha_memory = Deviator4::Zero();
  double m_memory = 0;
};

enum class SanisandMsStatus { Elastic = 0, Plastic = 1, PressureFloor = 2 };

struct SanisandMsUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  SanisandMsState state;
  SanisandMsStatus status = SanisandMsStatus::Elastic;
  int substeps = 0;
};

void validate_sanisand_ms(const SanisandMsParameters& p);

double sanisand_ms_critical_void_ratio(const SanisandMsParameters& p, double pressure);
SanisandMsState sanisand_ms_initial_state(const SanisandMsParameters& p, const Stress4& sigma);
double sanisand_ms_shear_modulus(const SanisandMsParameters& p, const Stress4& sigma, const SanisandMsState& state);
Tangent4 sanisand_ms_elastic_tangent(const SanisandMsParameters& p, const Stress4& sigma, const SanisandMsState& state);
double sanisand_ms_stress_level(const SanisandMsParameters& p, const Stress4& sigma, const SanisandMsState& state);

SanisandMsUpdate sanisand_ms_update(const SanisandMsParameters& p, const Stress4& sigma_n, const SanisandMsState& state,
                                    const Strain4& d_eps);

}
