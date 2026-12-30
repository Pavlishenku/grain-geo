#pragma once
#include "grain/geo/mohr_coulomb.h"

namespace grain::geo {

struct NgiAdpParameters {
  double G = 0, nu = 0;
  double s_A = 0, s_P = 0, s_DSS = 0;
  double s_C = 0;
  double tau_0 = 0;
  double gamma_C = 0, gamma_E = 0, gamma_DSS = 0;
  bool perfectly_plastic = false;
};

struct NgiAdpUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  double gamma_p = 0;
  double mobilisation = 0;
  PlasticStatus status = PlasticStatus::Elastic;
};

void validate_ngi_adp(const NgiAdpParameters& p);

double ngi_adp_extension_strength(const NgiAdpParameters& p);

double ngi_adp_stress_level(const NgiAdpParameters& p, const Stress4& sigma);
double ngi_adp_plastic_strain(const NgiAdpParameters& p, const Stress4& sigma);
Stress4 ngi_adp_bounded(const NgiAdpParameters& p, const Stress4& sigma);

NgiAdpUpdate ngi_adp_update(const NgiAdpParameters& p, const Stress4& sigma_n, double gamma_p_n, const Strain4& d_eps);

}
