#include "grain/geo/pm4silt.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kLargestAngle = 60 * kPi / 180;
constexpr double kRotatedDilatancy = 3;
constexpr double kWetDistance = 0.02;
constexpr double kWetState = 0.1;
constexpr double kLooseContraction = 3;
constexpr double kPressureFloorStrength = 1.0 / 8;
constexpr double kPressureFloorRatio = 1.0 / 200;
constexpr double kLargestPorePressureRatio = 0.99;
constexpr double kSmallestFabricFactor = 1e-9;

Pm4Constants constants(const Pm4SiltParameters& p) {
  Pm4Constants c;
  c.name = "PM4Silt";
  c.G_0 = p.G_0, c.n_G = p.n_G, c.p_A = p.p_A, c.nu = p.nu, c.C_GD = p.C_GD;
  c.h_0 = p.h_0, c.C_Kaf = p.C_Kaf, c.C_DR = kRotatedDilatancy, c.c_z = p.c_z, c.m = p.m;
  c.contraction_bound = 1, c.bound_fades = true, c.full_contraction = 8;
  c.loose_rotation = false;
  return c;
}

class SiltLaw : public Pm4Law {
 public:
  explicit SiltLaw(const Pm4SiltParameters& p) : Pm4Law(constants(p)), par(p) {}
  Pm4Surfaces surfaces(const Pm4State& st, double p) const override {
    const double x = std::log(p / (par.F_su * st.critical_pressure)) - (1 + par.e_0) * st.volumetric_strain / par.lambda;
    return {x, pm4silt_bounding_ratio(par, x), pm4silt_dilatancy_ratio(par, x)};
  }
  double largest_ratio(const Pm4Surfaces& at) const override { return std::max(at.M_b, at.M_d); }
  double contraction_divider(const Pm4Surfaces& at, double b) const override {
    const double lag = std::max(kLooseContraction - at.index, 0.0);
    return par.h_p0 * std::exp(-0.7 + 0.2 * lag * lag) * wet_factor(at.index, b);
  }
  double least_fabric_factor(const Pm4State&) const override { return kSmallestFabricFactor; }
  Pm4State initial_state(const Stress4& sigma) const override;

 private:
  static double wet_factor(double x, double b) {
    const double far = std::pow(b, 4) / (std::pow(b, 4) + std::pow(kWetDistance, 4));
    return std::min(far + 1 / (1 + (x / kWetState) * (x / kWetState)), 1.0);
  }
  const Pm4SiltParameters& par;
};

Pm4State SiltLaw::initial_state(const Stress4& sigma) const {
  PlaneStress at = plane_stress(sigma);
  const double least = kPressureFloorRatio * par.p_A;
  if (at.p < least) at = {least, PlaneDeviator::Zero()};
  Pm4State st;
  st.initialised = true;
  const double s_u = pm4silt_strength(par, sigma);
  const double vertical = std::max(-sigma(1), least);
  st.critical_pressure = s_u / std::sin(par.phi_cv);
  st.p_min = par.r_u_max ? (1 - std::min(*par.r_u_max, kLargestPorePressureRatio)) * at.p / 2
                         : std::min(kPressureFloorStrength * st.critical_pressure, at.p / 2);
  st.p_min = std::max(st.p_min, least);
  st.p_min2 = st.p_min;
  st.A_d0 = par.A_d0;
  st.z_max = par.z_max.value_or(std::clamp(40 * s_u / vertical, 10.0, 20.0));
  st.C_eps = par.C_eps.value_or(std::clamp(0.5 + 1.2 * (s_u / vertical - 0.25), 0.5, 1.3));
  st.out_of_plane = std::max(-sigma(2) / at.p, 0.0);
  const double largest = largest_ratio(surfaces(st, at.p));
  PlaneDeviator alpha = at.ratio();
  if (plane_stress_ratio(alpha) > largest) alpha *= (largest - par.m) / plane_stress_ratio(alpha);
  pm4_start_memory(alpha, alpha, at.p, &st);
  return st;
}

}

void validate_pm4silt(const Pm4SiltParameters& p) {
  const auto need = [](bool ok, const char* message) {
    if (!ok) throw Error(std::string("PM4Silt : ") + message);
  };
  need(p.s_u.has_value() != p.s_u_ratio.has_value(), "donner soit la résistance s_u, soit le rapport s_u / σ'v");
  need(!p.s_u || *p.s_u > 0, "la résistance non drainée s_u doit être positive");
  need(!p.s_u_ratio || *p.s_u_ratio > 0, "le rapport de résistance s_u / σ'v doit être positif");
  need(p.G_0 > 0, "le coefficient de module de cisaillement G_0 doit être positif");
  need(p.h_p0 > 0, "le paramètre de contractance h_p0 doit être positif");
  need(p.F_su > 0 && p.F_su <= 1, "la réduction F_su doit être comprise dans ]0 ; 1]");
  need(p.p_A > 0, "la pression atmosphérique p_A doit être positive");
  need(p.n_G >= 0 && p.n_G <= 1, "l'exposant n_G doit être compris dans [0 ; 1]");
  need(p.h_0 > 0, "h_0 doit être positif");
  need(p.e_0 > 0, "l'indice des vides e_0 doit être positif");
  need(p.lambda > 0, "la pente lambda de la ligne d'état critique doit être positive");
  need(p.phi_cv > 0 && p.phi_cv < kLargestAngle, "l'angle de l'état critique phi_cv doit être compris dans ]0 ; 60°[");
  need(p.n_b_wet >= 0.01 && p.n_b_wet <= 1, "n_b,wet doit être compris dans [0,01 ; 1]");
  need(p.n_b_dry > 0, "n_b,dry doit être positif");
  need(p.n_d >= 0, "n_d ne peut être négatif");
  need(p.A_d0 > 0, "A_d0 doit être positif");
  need(!p.r_u_max || (*p.r_u_max >= 0 && *p.r_u_max < 1), "r_u,max doit être compris dans [0 ; 1[");
  need(!p.z_max || *p.z_max > 0, "z_max doit être positif");
  need(p.c_z > 0, "c_z doit être positif");
  need(!p.C_eps || *p.C_eps >= 0, "C_eps ne peut être négatif");
  need(p.C_GD >= 1, "C_GD doit être supérieur ou égal à 1");
  need(p.C_Kaf >= 0, "C_Kaf ne peut être négatif");
  need(p.nu >= 0 && p.nu < 0.5, "nu doit être compris dans [0 ; 0,5[");
  need(p.m > 0 && p.m < 0.1, "la taille m du domaine élastique doit être comprise dans ]0 ; 0,1[");
}

double pm4silt_strength(const Pm4SiltParameters& p, const Stress4& sigma) {
  if (p.s_u) return *p.s_u;
  return *p.s_u_ratio * std::max(-sigma(1), kPressureFloorRatio * p.p_A);
}
double pm4silt_bounding_ratio(const Pm4SiltParameters& p, double x) {
  const double M = 2 * std::sin(p.phi_cv);
  if (x >= 0) return M * std::exp(-p.n_b_wet * x);
  const double C_Mb = 1 / (std::pow(2 * std::sin(kLargestAngle) / M, 1 / p.n_b_dry) - 1);
  return M * std::pow((1 + C_Mb) / (std::exp(x) + C_Mb), p.n_b_dry);
}
double pm4silt_dilatancy_ratio(const Pm4SiltParameters& p, double x) { return 2 * std::sin(p.phi_cv) * std::exp(p.n_d * x); }

Pm4SiltState pm4silt_initial_state(const Pm4SiltParameters& p, const Stress4& sigma) {
  return SiltLaw(p).initial_state(sigma);
}
double pm4silt_shear_modulus(const Pm4SiltParameters& p, const Stress4& sigma, const Pm4SiltState& state) {
  return pm4_shear_modulus(SiltLaw(p), sigma, state);
}
Tangent4 pm4silt_elastic_tangent(const Pm4SiltParameters& p, const Stress4& sigma, const Pm4SiltState& state) {
  return pm4_elastic_tangent(SiltLaw(p), sigma, state);
}

double pm4silt_stress_level(const Pm4SiltParameters& p, const Stress4& sigma, const Pm4SiltState& state) {
  const PlaneStress at = plane_stress(sigma);
  const SiltLaw law(p);
  const Pm4SiltState st = state.initialised ? state : law.initial_state(sigma);
  if (at.p < st.p_min) return 1;
  return plane_stress_ratio(at.ratio()) / law.surfaces(st, at.p).M_b;
}

Pm4SiltUpdate pm4silt_update(const Pm4SiltParameters& p, const Stress4& sigma_n, const Pm4SiltState& state,
                             const Strain4& d_eps) {
  return pm4_update(SiltLaw(p), sigma_n, state, d_eps);
}

}
