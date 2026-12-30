#include "grain/geo/casm.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"
#include "grain/geo/critical_state_point.h"

namespace grain::geo {

namespace {

using namespace critical_state;

constexpr double kCriticalLinePressure = 1e3;
constexpr double kLeastExtensionRatio = 0.6;

double lode_shape(const CasmParameters& par) {
  const double sine = 3 * par.M / (6 + par.M);
  const double a = par.M_e ? *par.M_e / par.M : (3 - sine) / (3 + sine);
  return a * a * a * a;
}

Tangent4 elasticity(const CasmParameters& par, double p, double e) {
  const double K = (1 + e) * std::max(p, kPressureFloor) / par.kappa;
  return isotropic_elasticity(K, 3 * (1 - 2 * par.nu) / (2 * (1 + par.nu)) * K);
}

Variables variables(const Stress4& sigma, double p_0, double e) {
  Variables y;
  y << sigma, p_0, e;
  return y;
}

struct Law {
  const CasmParameters& par;

  static const char* name() { return "CASM"; }
  static std::string locked() { return "CASM : la surface de charge se contracte plus vite que le sol ne se décharge"; }
  critical_state::Invariants invariants(const Variables& y) const { return critical_state::invariants(stress_of(y), kCasmVertex); }
  double shear_term(const critical_state::Invariants& v) const {
    return std::pow(v.q / (v.p * casm_critical_ratio(par, v.x)), par.n);
  }
  double yield_value(const Variables& y) const {
    const critical_state::Invariants v = invariants(y);
    return shear_term(v) * std::log(par.r) + std::log(v.p / y(kHardeningPressure));
  }
  static double hardening_slope(const Variables&) { return 1; }
  double largest_deviator(const Variables& y) const {
    const critical_state::Invariants v = invariants(y);
    const double term = std::max(std::log(y(kHardeningPressure) / v.p) / std::log(par.r), 0.0);
    return casm_critical_ratio(par, v.x) * v.p * std::pow(term, 1 / par.n);
  }
  Rate elastic_rate(const Variables& y) const { return critical_state::elastic_rate(elasticity(par, pressure(y), y(kVoid)), y(kVoid)); }
  Plasticity plasticity(const Variables& y) const {
    Plasticity out;
    out.elastic = elastic_rate(y);
    const critical_state::Invariants v = invariants(y);
    const double M_x = casm_critical_ratio(par, v.x), a4 = lode_shape(par);
    const double shear = par.n * shear_term(v) * std::log(par.r);
    const double dM = M_x * (1 - a4) / (4 * (1 + a4 - (1 - a4) * v.x));
    Eigen::Matrix<double, 1, 6> df;
    df.head<4>() = (v.p * shear * (v.dq / v.q - dM / M_x * v.dx) - (1 - shear) / 3 * kVolume).transpose();
    df(kHardeningPressure) = -v.p / y(kHardeningPressure);
    df(kVoid) = 0;
    const double D = casm_dilatancy(par, v.q / v.p, M_x), unit = 1 / std::sqrt(1 + D * D);
    const Eigen::Vector4d deviatoric = v.dq - (v.dq(0) + v.dq(1) + v.dq(2)) / 3 * kVolume;
    const Eigen::Vector4d flow = unit * (deviatoric - D / 3 * kVolume);
    out.back.head<4>() = -out.elastic.topRows<4>() * flow;
    out.back(kHardeningPressure) = (1 + y(kVoid)) * y(kHardeningPressure) / (par.lambda - par.kappa) * unit * D;
    out.back(kVoid) = 0;
    out.loading = df * out.elastic;
    out.hardening = -(df * out.back)(0);
    return out;
  }
};

CasmStatus status_of(Status s) {
  return s == Status::Yield ? CasmStatus::Yield : s == Status::PressureFloor ? CasmStatus::PressureFloor : CasmStatus::Elastic;
}

}

void validate_casm(const CasmParameters& p) {
  const auto need = [](bool ok, const char* message) {
    if (!ok) throw Error(std::string("CASM : ") + message);
  };
  need(p.kappa > 0, "l'indice de gonflement kappa doit être positif");
  need(p.lambda > p.kappa, "l'indice de compression lambda doit dépasser kappa");
  need(p.nu >= 0 && p.nu < 0.5, "nu doit être compris dans [0 ; 0,5[");
  need(p.M > 0 && p.M < 3, "la pente M de la ligne d'état critique doit être comprise dans ]0 ; 3[");
  need(p.n >= 1, "l'exposant n de la surface de charge doit être supérieur ou égal à 1");
  need(p.r > 1, "le rapport d'espacement r doit être supérieur à 1");
  need(!p.M_e || (*p.M_e >= kLeastExtensionRatio * p.M && *p.M_e <= p.M),
       "la pente M_e en extension doit être comprise entre 0,6 M et M");
  need(p.M_e || std::pow(lode_shape(p), 0.25) >= kLeastExtensionRatio,
       "l'angle de frottement critique de M dépasse 48,6° : donner la pente M_e en extension, d'au moins 0,6 M");
  need(!p.m || *p.m > 0, "la constante m de la dilatance de Yu doit être positive");
}

double casm_critical_ratio(const CasmParameters& p, double x) {
  const double a4 = lode_shape(p);
  return p.M * std::pow(2 * a4 / (1 + a4 - (1 - a4) * x), 0.25);
}

double casm_flow_constant(const CasmParameters& p) {
  if (p.m) return *p.m;
  const double M = p.M, eta = 3 * M / (6 - M);
  return 2.0 / 3 * p.lambda / (p.lambda - p.kappa) * (std::pow(M, p.n) - std::pow(eta, p.n)) / std::pow(eta, p.n - 1);
}

double casm_dilatancy(const CasmParameters& p, double eta, double M_x) {
  if (p.dilatancy == CasmParameters::Dilatancy::Rowe) return 9 * (M_x - eta) / (9 + 3 * M_x - 2 * M_x * eta);
  return (std::pow(M_x, p.n) - std::pow(eta, p.n)) / (casm_flow_constant(p) * std::pow(eta, p.n - 1));
}

double casm_equivalent_pressure(const CasmParameters& p, const Stress4& sigma) {
  const critical_state::Invariants v = critical_state::invariants(floored(sigma), kCasmVertex);
  return v.p * std::exp(Law{p}.shear_term(v) * std::log(p.r));
}

double casm_preconsolidation(const CasmParameters& p, double Gamma, const Stress4& sigma, double e) {
  const double N = Gamma + (p.lambda - p.kappa) * std::log(p.r);
  const double ln_p = std::log(critical_state::invariants(floored(sigma), kCasmVertex).p / kCriticalLinePressure);
  return kCriticalLinePressure * std::exp((N - (1 + e) - p.kappa * ln_p) / (p.lambda - p.kappa));
}

double casm_modulus(const CasmParameters& p, const Stress4& sigma, double e) {
  const double pressure = -(sigma(0) + sigma(1) + sigma(2)) / 3;
  return 3 * (1 - 2 * p.nu) * (1 + e) * std::max(pressure, kPressureFloor) / p.kappa;
}

double casm_stress_level(const CasmParameters& p, const Stress4& sigma) {
  const critical_state::Invariants v = critical_state::invariants(floored(sigma), kCasmVertex);
  return v.q / v.p / casm_critical_ratio(p, v.x);
}

CasmUpdate casm_update(const CasmParameters& p, const Stress4& sigma_n, double p_0_n, double e_n, const Strain4& d_eps) {
  if (!(e_n > 0)) throw Error("CASM : l'indice des vides doit être positif");
  const Outcome r = integrate(Law{p}, variables(floored(sigma_n), std::max(p_0_n, kPressureFloor), e_n), d_eps);
  CasmUpdate out;
  out.sigma = stress_of(r.y);
  out.D = r.D;
  out.p_0 = r.y(kHardeningPressure);
  out.e = r.y(kVoid);
  out.status = status_of(r.status);
  return out;
}

}
