#include "grain/geo/pm4sand.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kLooseDilatancy = 1.24;
constexpr double kPressureFloorRatio = 1.0 / 200;
constexpr double kPressureFloor2Ratio = 1.0 / 20;
constexpr double kLargestInitialRatio = 0.9;
constexpr double kLargestZMax = 20;
constexpr double kContractionBound = 1.5;
constexpr double kFullContraction = 18;

double relative_density(const Pm4SandParameters& par, const Pm4SandState& st) {
  const double e_0 = par.e_max - par.D_R * (par.e_max - par.e_min);
  return par.D_R + (1 + e_0) * st.volumetric_strain / (par.e_max - par.e_min);
}

Pm4Constants constants(const Pm4SandParameters& p) {
  Pm4Constants c;
  c.name = "PM4Sand";
  c.G_0 = p.G_0, c.n_G = 0.5, c.p_A = p.p_A, c.nu = p.nu, c.C_GD = p.C_GD;
  c.h_0 = pm4sand_modulus_ratio(p), c.C_Kaf = pm4sand_static_shear(p), c.C_DR = pm4sand_rotated_dilatancy(p);
  c.c_z = p.c_z, c.m = p.m, c.C_D = p.C_D;
  c.contraction_bound = kContractionBound, c.full_contraction = kFullContraction;
  return c;
}

class SandLaw : public Pm4Law {
 public:
  explicit SandLaw(const Pm4SandParameters& p) : Pm4Law(constants(p)), par(p) {}
  Pm4Surfaces surfaces(const Pm4State& st, double p) const override {
    const double xi_R = pm4sand_relative_state(par, p, relative_density(par, st));
    return {xi_R, pm4sand_bounding_ratio(par, xi_R), pm4sand_dilatancy_ratio(par, xi_R)};
  }
  double largest_ratio(const Pm4Surfaces& at) const override { return std::max(at.M_b, at.M_d); }
  double contraction_divider(const Pm4Surfaces& at, double) const override {
    const double lag = 0.5 - std::min(at.index, 0.5);
    return par.h_p0 * std::exp(-0.7 + 7 * lag * lag);
  }
  double least_fabric_factor(const Pm4State& st) const override { return 1 / (1 + st.z_max / 2); }
  Pm4State initial_state(const Stress4& sigma) const override;

 private:
  const Pm4SandParameters& par;
};

Pm4State SandLaw::initial_state(const Stress4& sigma) const {
  PlaneStress at = plane_stress(sigma);
  const double p_min = kPressureFloorRatio * std::max(at.p, par.p_A);
  if (at.p < p_min) at = {p_min, PlaneDeviator::Zero()};
  Pm4State st;
  st.initialised = true;
  st.p_min = p_min;
  st.p_min2 = std::max(kPressureFloor2Ratio * at.p, 10 * p_min);
  st.C_eps = pm4sand_strain_accumulation(par);
  const Pm4Surfaces m = surfaces(st, at.p);
  st.A_d0 = par.A_d0.value_or(m.index < 0 && m.M_b < 2 ? 2.5 * (std::asin(m.M_b / 2) - par.phi_cv) / (m.M_b - m.M_d)
                                                       : kLooseDilatancy);
  st.z_max = par.z_max.value_or(std::min(0.7 * std::exp(-6.1 * m.index), kLargestZMax));
  st.out_of_plane = std::max(-sigma(2) / at.p, 0.0);
  PlaneDeviator r = at.ratio();
  const double M_cur = std::min(plane_stress_ratio(r), largest_ratio(m));
  if (plane_stress_ratio(r) > M_cur) r *= M_cur / plane_stress_ratio(r);
  st.stress_ratio_factor = pm4_stress_ratio_effect(M_cur, m.M_b);
  const PlaneDeviator r_in =
      M_cur > kLargestInitialRatio * m.M_b ? PlaneDeviator(kLargestInitialRatio * m.M_b / M_cur * r) : r;
  pm4_start_memory(r, r_in, at.p, &st);
  return st;
}

}

double pm4sand_modulus_ratio(const Pm4SandParameters& p) { return p.h_0.value_or(std::max((0.25 + p.D_R) / 2, 0.3)); }
double pm4sand_strain_accumulation(const Pm4SandParameters& p) {
  return p.C_eps.value_or(std::clamp(0.5 - 0.3 * (p.D_R - 0.55) / 0.2, 0.2, 0.5));
}
double pm4sand_rotated_dilatancy(const Pm4SandParameters& p) {
  return p.C_DR.value_or(std::min(5 + 25 * (p.D_R - 0.35), 10.0));
}
double pm4sand_static_shear(const Pm4SandParameters& p) {
  const double x = p.D_R - 0.26;
  return p.C_Kaf.value_or(std::clamp(5 + 220 * x * x * x, 4.0, 35.0));
}

void validate_pm4sand(const Pm4SandParameters& p) {
  const auto need = [](bool ok, const char* message) {
    if (!ok) throw Error(std::string("PM4Sand : ") + message);
  };
  need(p.D_R > 0 && p.D_R < 1.2, "la densité relative apparente D_R doit être comprise dans ]0 ; 1,2[");
  need(p.G_0 > 0, "le coefficient de module de cisaillement G_0 doit être positif");
  need(p.h_p0 > 0, "le paramètre de contractance h_p0 doit être positif");
  need(p.p_A > 0, "la pression atmosphérique p_A doit être positive");
  need(!p.h_0 || *p.h_0 > 0, "h_0 doit être positif");
  need(p.e_min > 0 && p.e_max > p.e_min, "les indices des vides doivent vérifier 0 < e_min < e_max");
  need(p.n_b >= 0 && p.n_d >= 0, "n_b et n_d ne peuvent être négatifs");
  need(!p.A_d0 || *p.A_d0 > 0, "A_d0 doit être positif");
  need(!p.z_max || *p.z_max > 0, "z_max doit être positif");
  need(p.c_z > 0, "c_z doit être positif");
  need(!p.C_eps || *p.C_eps >= 0, "C_eps ne peut être négatif");
  need(p.phi_cv > 0 && p.phi_cv < kPi / 2, "l'angle de l'état critique phi_cv doit être compris dans ]0 ; 90°[");
  need(p.nu >= 0 && p.nu < 0.5, "nu doit être compris dans [0 ; 0,5[");
  need(p.C_GD >= 1, "C_GD doit être supérieur ou égal à 1");
  need(!p.C_DR || *p.C_DR > 0, "C_DR doit être positif");
  need(!p.C_Kaf || *p.C_Kaf >= 0, "C_Kaf ne peut être négatif");
  need(p.C_D > 0, "C_D doit être positif");
  need(p.R > 0 && p.Q > 0, "les paramètres Q et R de Bolton doivent être positifs");
  need(p.m > 0 && p.m < 0.1, "la taille m du domaine élastique doit être comprise dans ]0 ; 0,1[");
}

double pm4sand_relative_state(const Pm4SandParameters& p, double pressure, double D_R) {
  return p.R / (p.Q - std::log(100 * pressure / p.p_A)) - D_R;
}
double pm4sand_bounding_ratio(const Pm4SandParameters& p, double xi_R) {
  return 2 * std::sin(p.phi_cv) * std::exp(-(xi_R > 0 ? p.n_b / 4 : p.n_b) * xi_R);
}
double pm4sand_dilatancy_ratio(const Pm4SandParameters& p, double xi_R) {
  return 2 * std::sin(p.phi_cv) * std::exp((xi_R > 0 ? 4 * p.n_d : p.n_d) * xi_R);
}

Pm4SandState pm4sand_initial_state(const Pm4SandParameters& p, const Stress4& sigma) {
  return SandLaw(p).initial_state(sigma);
}
double pm4sand_shear_modulus(const Pm4SandParameters& p, const Stress4& sigma, const Pm4SandState& state) {
  return pm4_shear_modulus(SandLaw(p), sigma, state);
}
Tangent4 pm4sand_elastic_tangent(const Pm4SandParameters& p, const Stress4& sigma, const Pm4SandState& state) {
  return pm4_elastic_tangent(SandLaw(p), sigma, state);
}

double pm4sand_stress_level(const Pm4SandParameters& par, const Stress4& sigma) {
  const PlaneStress at = plane_stress(sigma);
  if (at.p < kPressureFloorRatio * par.p_A) return 1;
  return plane_stress_ratio(at.ratio()) / pm4sand_bounding_ratio(par, pm4sand_relative_state(par, at.p, par.D_R));
}

Pm4SandUpdate pm4sand_update(const Pm4SandParameters& p, const Stress4& sigma_n, const Pm4SandState& state,
                             const Strain4& d_eps) {
  return pm4_update(SandLaw(p), sigma_n, state, d_eps);
}

}
