#pragma once
#include <limits>

#include "grain/geo/principal_space.h"
#include "grain/geo/small_strain.h"

namespace grain::geo {

constexpr double kMinimumStressRatio = 0.01;

struct HardeningSoilParameters {
  double E50_ref = 0, Eoed_ref = 0, Eur_ref = 0;
  double m = 0.5;
  double nu_ur = 0.2;
  double p_ref = 100e3;
  double K0_nc = 0;
  double c = 0, phi = 0, psi = 0;
  double R_f = 0.9;
  double tensile_strength = 0;
  double e_init = 0;
  double e_max = std::numeric_limits<double>::infinity();
  bool cap = true;
  double G0_ref = 0, gamma_07 = 0;
};

struct HardeningSoilModel {
  HardeningSoilParameters p;
  double K0_nc = 0;
  double alpha = 0, beta = 0;
};

HardeningSoilModel hardening_soil_model(const HardeningSoilParameters& p);

struct HardeningState {
  double gamma_p = 0;
  double p_p = 0;
  double volumetric_strain = 0;
  SmallStrainHistory small_strain;
};

enum class HardeningStatus { Elastic = 0, ShearHardening = 1, Cap = 2, MohrCoulomb = 3, TensionCutOff = 4 };

struct HardeningUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  HardeningState state;
  HardeningStatus status = HardeningStatus::Elastic;
  double stiffness_ratio = 1;
};

double hardening_void_ratio(const HardeningSoilParameters& p, const HardeningState& k);
bool hardening_dilatancy_cut_off(const HardeningSoilParameters& p, const HardeningState& k);
double hardening_stiffness_factor(const HardeningSoilParameters& p, double s_A);

double hardening_vibration_modulus(const HardeningSoilParameters& p, const Stress4& sigma);
double hardening_cap_pressure(const HardeningSoilModel& m, const Stress4& sigma);
double hardening_shear_measure(const HardeningSoilModel& m, const Stress4& sigma);

double hardening_dilatancy(const HardeningSoilParameters& p, const Stress4& sigma, const HardeningState& k);

HardeningUpdate hardening_soil_update(const HardeningSoilModel& m, const Stress4& sigma_n, const HardeningState& k_n,
                                      const Strain4& d_eps);

}
