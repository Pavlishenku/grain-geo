#pragma once
#include "grain/geo/principal_space.h"

namespace grain::geo {

constexpr double kMinimumPressure = 1e3;

struct SoftSoilParameters {
  double lambda_star = 0, kappa_star = 0;
  double nu_ur = 0.15;
  double K0_nc = 0;
  double c = 0, phi = 0, psi = 0;
  double tensile_strength = 0;
  double mu_star = 0;
  double tau = 86400;
};

struct SoftSoilModel {
  SoftSoilParameters p;
  double K0_nc = 0;
  double M = 0;
};

SoftSoilModel soft_soil_model(const SoftSoilParameters& p);

enum class SoftSoilStatus { Elastic = 0, Cap = 1, MohrCoulomb = 2, TensionCutOff = 3 };

struct SoftSoilUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  double p_p = 0;
  SoftSoilStatus status = SoftSoilStatus::Elastic;
};

double soft_soil_modulus(const SoftSoilParameters& p, const Stress4& sigma);
double soft_soil_cap_pressure(const SoftSoilModel& m, const Stress4& sigma);

SoftSoilUpdate soft_soil_update(const SoftSoilModel& m, const Stress4& sigma_n, double p_p_n, const Strain4& d_eps,
                                double dt = 0);

}
