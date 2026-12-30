#pragma once
#include "grain/geo/principal_space.h"

namespace grain::geo {

struct SekiguchiOhtaParameters {
  double lambda_star = 0, kappa_star = 0;
  double nu_ur = 0.15;
  double M = 0;
  double K0_nc = 0;
  double alpha_star = 0;
  double reference_rate = 0;
};

enum class SekiguchiOhtaStatus { Elastic = 0, Yield = 1, CriticalState = 2, TensionCutOff = 3 };

struct SekiguchiOhtaUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  double p_p = 0;
  bool vertex = false;
  SekiguchiOhtaStatus status = SekiguchiOhtaStatus::Elastic;
};

void validate_sekiguchi_ohta(const SekiguchiOhtaParameters& p);

double sekiguchi_ohta_modulus(const SekiguchiOhtaParameters& p, const Stress4& sigma);
double sekiguchi_ohta_equivalent_pressure(const SekiguchiOhtaParameters& p, const Stress4& sigma);

SekiguchiOhtaUpdate sekiguchi_ohta_update(const SekiguchiOhtaParameters& p, const Stress4& sigma_n, double p_p_n,
                                          const Strain4& d_eps, double dt = 0);

}
