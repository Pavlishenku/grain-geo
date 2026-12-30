#pragma once
#include <optional>

#include "grain/geo/mohr_coulomb.h"

namespace grain::geo {

struct ConcreteParameters {
  enum class Strength { CebFip = 0, J1 = 1, J2 = 2, J3 = 3 };
  double E_28 = 0, nu = 0.2;
  double f_c28 = 0, f_t28 = 0;
  double f_c0n = 0.15, f_cfn = 0.1, f_cun = 0.1;
  double f_tun = 0;
  double G_c28 = 0, G_t28 = 0;
  double phi_max = 0.6981317007977318, psi = 0;
  double a = 18;
  double eps_cp_1h = 1e-3, eps_cp_8h = 1e-3, eps_cp_24h = 1e-3;
  double t_hydr = 28 * 86400.0;
  double E_ratio = 1;
  Strength strength = Strength::CebFip;
  double f_c_ratio = 1;
  double phi_cr = 0, t50_cr = 0;
  double eps_shr = 0, t50_shr = 0;
  double gamma_fc = 1, gamma_ft = 1;
  double initial_age = 0;
  std::optional<double> L_eq;
};

struct ConcreteState {
  bool initialised = false;
  double age = 0;
  double H_c = 0, H_t = 0;
  Stress4 creep = Stress4::Zero();
};

ConcreteState started(const ConcreteParameters& p, const ConcreteState& state);

void validate_concrete(const ConcreteParameters& p);

double concrete_modulus(const ConcreteParameters& p, double t);
double concrete_compressive_strength(const ConcreteParameters& p, double t);
double concrete_tensile_strength(const ConcreteParameters& p, double t);
double concrete_peak_strain(const ConcreteParameters& p, double t);
double concrete_shrinkage(const ConcreteParameters& p, double t);
double concrete_confined_peak_strain(const ConcreteParameters& p, double t, double p_mean);

double concrete_equivalent_length(double area, int n_points);

struct ConcreteStrength {
  double compression = 0, tension = 0;
};
ConcreteStrength concrete_strength(const ConcreteParameters& p, const ConcreteState& at, double L_eq);
MohrCoulombParameters concrete_surface(const ConcreteParameters& p, const ConcreteState& at, double L_eq);

struct ConcreteUtilisation {
  double compression = 0, tension = 0;
};
ConcreteUtilisation concrete_utilisation(const ConcreteParameters& p, const Stress4& sigma, const ConcreteState& at,
                                         double L_eq);

struct ConcreteUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  PlasticStatus status = PlasticStatus::Elastic;
  Strain4 exchange = Strain4::Zero();
  ConcreteState state;
};
ConcreteUpdate concrete_update(const ConcreteParameters& p, double L_eq, const Stress4& sigma_n,
                               const ConcreteState& state, const Strain4& d_eps, double dt);

}
