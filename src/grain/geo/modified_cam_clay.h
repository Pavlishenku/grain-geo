#pragma once
#include "grain/geo/principal_space.h"

namespace grain::geo {

struct ModifiedCamClayParameters {
  double lambda = 0, kappa = 0;
  double nu = 0.2;
  double M = 0;
};

enum class ModifiedCamClayStatus { Elastic = 0, Yield = 1, TensionCutOff = 2 };

struct ModifiedCamClayUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  double p_c = 0;
  double e = 0;
  ModifiedCamClayStatus status = ModifiedCamClayStatus::Elastic;
};

void validate_modified_cam_clay(const ModifiedCamClayParameters& p);

double modified_cam_clay_modulus(const ModifiedCamClayParameters& p, const Stress4& sigma, double e);
double modified_cam_clay_equivalent_pressure(const ModifiedCamClayParameters& p, const Stress4& sigma);

ModifiedCamClayUpdate modified_cam_clay_update(const ModifiedCamClayParameters& p, const Stress4& sigma_n, double p_c_n,
                                               double e_n, const Strain4& d_eps);

}
