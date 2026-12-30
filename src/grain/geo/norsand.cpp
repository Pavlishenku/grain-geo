#include "grain/geo/norsand.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"
#include "grain/geo/critical_state_point.h"

namespace grain::geo {

namespace {

constexpr double kCriticalLinePressure = 1e3;
constexpr int kInitialIterations = 100;

using namespace critical_state;
constexpr int kImage = kHardeningPressure;

double lode_shape(const NorSandParameters& par) {
  const double c = 3 / (3 + par.M_tc);
  return c * c * c * c;
}

double shear_modulus(const NorSandParameters& par, double p) {
  return par.G_ref * std::pow(std::max(p, kNorSandPressureFloor) / par.p_ref, par.n_G);
}
double bulk_ratio(const NorSandParameters& par) { return 2 * (1 + par.nu) / (3 * (1 - 2 * par.nu)); }

struct Image {
  double psi = 0, M_tc = 0, slope = 0;
};
Image image(const NorSandParameters& par, double p_i, double e) {
  Image i;
  i.psi = e - norsand_critical_void_ratio(par, p_i);
  i.M_tc = norsand_image_ratio(par, i.psi);
  if (i.M_tc > kLeastImageRatio * par.M_tc) i.slope = (i.psi > 0 ? -1 : 1) * par.N * norsand_image_dilatancy(par);
  return i;
}

double yield_value(const NorSandParameters& par, const Variables& y) {
  const Invariants v = invariants(stress_of(y), kNorSandVertex);
  return v.q / v.p - image(par, y(kImage), y(kVoid)).M_tc * norsand_lode_function(par, v.x) * (1 + std::log(y(kImage) / v.p));
}

Tangent4 elasticity(const NorSandParameters& par, double p) {
  const double G = shear_modulus(par, p), K = bulk_ratio(par) * G;
  return isotropic_elasticity(K, G);
}

Plasticity plasticity(const NorSandParameters& par, const Variables& y) {
  Plasticity out;
  out.elastic = elastic_rate(elasticity(par, pressure(y)), y(kVoid));
  const Invariants v = invariants(stress_of(y), kNorSandVertex);
  const Image i = image(par, y(kImage), y(kVoid));
  const double p = v.p, p_i = y(kImage), eta = v.q / p, g = norsand_lode_function(par, v.x), M_i = i.M_tc * g;
  const double level = 1 + std::log(p_i / p);
  const double D = M_i - eta;
  const double c4 = lode_shape(par);
  const double dg = -g * (c4 - 1) / (4 * (c4 + 1 + (c4 - 1) * v.x));
  const double df_dp = M_i * (1 - level);
  const double df_dpsi = -g * p * level * i.slope;
  Eigen::Matrix<double, 1, 6> df;
  df.head<4>() = (v.dq - df_dp / 3 * kVolume - i.M_tc * dg * p * level * v.dx).transpose();
  df(kImage) = -M_i * p / p_i + df_dpsi * par.lambda / p_i;
  df(kVoid) = df_dpsi;
  const double psi = y(kVoid) - norsand_critical_void_ratio(par, p);
  const double H = std::max(par.H_0 - par.H_psi * psi, kLeastHardening);
  const double p_max = p * std::exp(-norsand_image_dilatancy(par) * i.psi / i.M_tc);
  double h = H * g * p / p_i * (p_max - p_i);
  if (par.cap_softening) {
    const double K = bulk_ratio(par) * shear_modulus(par, p);
    h -= (1 - par.lambda * par.chi_tc / par.M_tc) * eta / M_i * K / p * D * p_i;
  }
  const Eigen::Vector4d normal = df.head<4>().transpose();
  const Eigen::Vector4d flow = normal - (D + normal(0) + normal(1) + normal(2)) / 3 * kVolume;
  out.back.head<4>() = -out.elastic.topRows<4>() * flow;
  out.back(kImage) = h;
  out.back(kVoid) = 0;
  out.loading = df * out.elastic;
  out.hardening = -(df * out.back)(0);
  return out;
}

Variables variables(const Stress4& sigma, const NorSandState& st) {
  Variables y;
  y << sigma, st.p_i, st.e;
  return y;
}

struct Law {
  const NorSandParameters& par;
  static const char* name() { return "NorSand"; }
  critical_state::Invariants invariants(const Variables& y) const { return critical_state::invariants(stress_of(y), kNorSandVertex); }
  double yield_value(const Variables& y) const { return geo::yield_value(par, y); }
  double hardening_slope(const Variables& y) const {
    return image(par, y(kImage), y(kVoid)).M_tc * norsand_lode_function(par, invariants(y).x);
  }
  double largest_deviator(const Variables& y) const {
    const critical_state::Invariants v = invariants(y);
    return v.q - yield_value(y) * v.p;
  }
  Plasticity plasticity(const Variables& y) const { return geo::plasticity(par, y); }
  Rate elastic_rate(const Variables& y) const { return critical_state::elastic_rate(elasticity(par, pressure(y)), y(kVoid)); }
  std::string locked() const {
    return std::string("NorSand : la surface de charge se contracte plus vite que le sol ne se décharge") +
           (par.cap_softening ? " ; l'adoucissement de la limite (cap_softening) est réservé au chargement non drainé" : "");
  }
};

NorSandStatus status_of(Status s) {
  return s == Status::Yield ? NorSandStatus::Yield : s == Status::PressureFloor ? NorSandStatus::PressureFloor : NorSandStatus::Elastic;
}

}

void validate_norsand(const NorSandParameters& p) {
  const auto need = [](bool ok, const char* message) {
    if (!ok) throw Error(std::string("NorSand : ") + message);
  };
  need(p.Gamma > 0, "l'indice des vides critique Gamma à 1 kPa doit être positif");
  need(p.lambda > 0, "la pente lambda de la ligne d'état critique doit être positive");
  need(p.M_tc > 0 && p.M_tc < 3, "le rapport critique M_tc doit être compris dans ]0 ; 3[");
  need(p.N >= 0 && p.N < 1, "le couplage volumique N doit être compris dans [0 ; 1[");
  need(p.chi_tc > 0, "la dilatance chi_tc doit être positive");
  need(p.lambda * p.chi_tc < p.M_tc, "lambda chi_tc doit rester inférieur à M_tc");
  need(p.H_0 > 0 || p.H_psi != 0, "le module d'écrouissage H_0 doit être positif");
  need(p.H_0 - p.H_psi * p.psi_0 > 0, "le module d'écrouissage H_0 - H_psi psi_0 doit être positif");
  need(p.G_ref > 0, "le module de cisaillement G_ref doit être positif");
  need(p.p_ref > 0, "la pression de référence p_ref doit être positive");
  need(p.n_G >= 0 && p.n_G <= 1, "l'exposant n_G doit être compris dans [0 ; 1]");
  need(p.nu >= 0 && p.nu < 0.5, "nu doit être compris dans [0 ; 0,5[");
  need(p.R >= 1, "la surconsolidation R doit être supérieure ou égale à 1");
  need(p.N * norsand_image_dilatancy(p) * std::fabs(p.psi_0) < (1 - kLeastImageRatio) * p.M_tc,
       "le paramètre d'état psi_0 est trop grand : le rapport M_i de l'état image s'annule");
}

double norsand_critical_void_ratio(const NorSandParameters& p, double pressure) {
  return p.Gamma - p.lambda * std::log(pressure / kCriticalLinePressure);
}

double norsand_image_dilatancy(const NorSandParameters& p) { return p.chi_tc / (1 - p.lambda * p.chi_tc / p.M_tc); }

double norsand_lode_function(const NorSandParameters& p, double x) {
  const double c4 = lode_shape(p);
  return std::pow(2 * c4 / (c4 + 1 + (c4 - 1) * x), 0.25);
}

double norsand_image_ratio(const NorSandParameters& p, double psi_i) {
  return std::max(p.M_tc - p.N * norsand_image_dilatancy(p) * std::fabs(psi_i), kLeastImageRatio * p.M_tc);
}

NorSandState norsand_initial_state(const NorSandParameters& par, const Stress4& sigma) {
  const Invariants v = invariants(floored(sigma), kNorSandVertex);
  NorSandState st;
  st.initialised = true;
  st.e = norsand_critical_void_ratio(par, v.p) + par.psi_0;
  if (!(st.e > 0)) throw Error("NorSand : l'indice des vides de l'état initial n'est pas positif");
  const double g = norsand_lode_function(par, v.x);
  double p_i = v.p;
  for (int k = 0; k < kInitialIterations; ++k) {
    const double next = v.p * std::exp(v.q / v.p / (image(par, p_i, st.e).M_tc * g) - 1);
    const bool done = std::fabs(next - p_i) <= 1e-14 * p_i;
    p_i = next;
    if (done) break;
  }
  st.p_i = par.R * p_i;
  return st;
}

double norsand_state_parameter(const NorSandParameters& par, const Stress4& sigma, const NorSandState& state) {
  if (!state.initialised) return par.psi_0;
  return state.e - norsand_critical_void_ratio(par, invariants(floored(sigma), kNorSandVertex).p);
}

double norsand_shear_modulus(const NorSandParameters& par, const Stress4& sigma) {
  return shear_modulus(par, invariants(sigma, kNorSandVertex).p);
}
Tangent4 norsand_elastic_tangent(const NorSandParameters& par, const Stress4& sigma) {
  return elasticity(par, invariants(sigma, kNorSandVertex).p);
}

double norsand_stress_level(const NorSandParameters& par, const Stress4& sigma) {
  const Invariants v = invariants(floored(sigma), kNorSandVertex);
  return v.q / v.p / (par.M_tc * norsand_lode_function(par, v.x));
}

NorSandUpdate norsand_update(const NorSandParameters& par, const Stress4& sigma_n, const NorSandState& state,
                             const Strain4& d_eps) {
  const NorSandState start = state.initialised ? state : norsand_initial_state(par, sigma_n);
  const Outcome r = integrate(Law{par}, variables(floored(sigma_n), start), d_eps);
  NorSandUpdate out;
  out.sigma = stress_of(r.y);
  out.D = r.D;
  out.state = {true, r.y(kImage), r.y(kVoid)};
  out.status = status_of(r.status);
  out.substeps = r.substeps;
  return out;
}

}
