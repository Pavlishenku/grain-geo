#include "grain/geo/sekiguchi_ohta.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "grain/core.h"
#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/principal_return.h"
#include "grain/geo/soft_soil.h"

namespace grain::geo {

namespace {

constexpr double kApexPressure = 1.0;
constexpr double kYieldTolerance = 1e-12;
constexpr double kNegligibleCreep = 1e-12;
constexpr double kCriticalTolerance = 1e-3;
constexpr int kScalarIterations = 200;
constexpr double kScalarTolerance = 4 * std::numeric_limits<double>::epsilon();
constexpr double kSteepestCriticalState = 3;
constexpr double kMaxExponent = 20;
constexpr double kNoDirection = 1e-14;

double contraction(const Stress4& a, const Stress4& b) { return a.head<3>().dot(b.head<3>()) + 2 * a(3) * b(3); }
double norm(const Stress4& a) { return std::sqrt(1.5 * contraction(a, a)); }
double pressure(const Stress4& s) { return -(s(0) + s(1) + s(2)) / 3; }
const Stress4 kUnit(1, 1, 1, 0);

double consolidation_ratio(const SekiguchiOhtaParameters& p) { return 3 * (1 - p.K0_nc) / (1 + 2 * p.K0_nc); }
Stress4 eta_0(const SekiguchiOhtaParameters& p) {
  return consolidation_ratio(p) * Stress4(1.0 / 3, -2.0 / 3, 1.0 / 3, 0);
}

double softplus(double u) { return u > 0 ? u + std::log1p(std::exp(-u)) : std::log1p(std::exp(u)); }
double logistic(double u) { return 1 / (1 + std::exp(-u)); }

constexpr double kSmallExponent = 1e-3;
double log_mean_decay(double z) {
  if (z < kSmallExponent) return -z / 2 + z * z / 24;
  return std::log(-std::expm1(-z) / z);
}
double log_mean_decay_slope(double z) {
  if (z < kSmallExponent) return -0.5 + z / 12;
  return 1 / std::expm1(z) - 1 / z;
}

struct ValueAndSlope {
  double value = 0, slope = 0;
};

template <class F>
double bracketed_root(const F& f, double a, double b) {
  double x = (a + b) / 2, before = std::fabs(b - a);
  for (int it = 0; it < kScalarIterations; ++it) {
    const ValueAndSlope v = f(x);
    if (v.value == 0) return x;
    (v.value > 0 ? a : b) = x;
    const double newton = x - v.value / v.slope;
    const bool inside = (newton - a) * (newton - b) < 0;
    double next = inside ? newton : (a + b) / 2;
    if (std::fabs(next - x) > before / 2) next = (a + b) / 2;
    before = std::fabs(next - x);
    const double tolerance = kScalarTolerance * (1 + std::fabs(x));
    x = next;
    if (before <= tolerance || std::fabs(b - a) <= tolerance) return x;
  }
  throw Error("Sekiguchi-Ohta : le retour plastique ne converge pas");
}

struct Evolution {
  double MD = 0;
  double x_p = 0;
  bool viscid = false;
  double alpha = 0;
  double ln_time = 0;
  bool timeless = true;
  double x_0 = 0;

  ValueAndSlope at(double x) const {
    if (!viscid) return {MD * (x - x_p), MD};
    if (timeless) return {};
    const double N = MD / alpha, z = N * std::fabs(x - x_0);
    const double u = ln_time + N * (std::max(x, x_0) - x_p) + log_mean_decay(z);
    const double slope = log_mean_decay_slope(z);
    return {alpha * softplus(u), alpha * logistic(u) * N * (x >= x_0 ? 1 + slope : -slope)};
  }
};

struct Return {
  const SekiguchiOhtaParameters& param;
  Evolution evolution;
  double K = 0, G = 0;
  double p_t = 0;
  Stress4 s_t = Stress4::Zero(), e0 = Stress4::Zero();

  struct State {
    double x = 0, e = 0, de = 0;
    double p = 0, x_ratio = 0;
    double q = 0;
    Stress4 a = Stress4::Zero();
    double A = 0, c = 0;
    Stress4 n = Stress4::Zero();
    double mu = 0;
    double F = 0;
  };
  State state(double x) const {
    State v;
    v.x = x;
    const ValueAndSlope e = evolution.at(x);
    v.e = e.value, v.de = e.slope;
    v.p = p_t - K * v.e;
    v.x_ratio = x - std::log(std::max(v.p, kApexPressure));
    v.q = param.M * v.p * v.x_ratio;
    v.a = s_t - v.p * e0;
    v.A = norm(v.a);
    if (v.A > kNoDirection * std::fabs(v.p)) v.n = 1.5 * v.a / v.A;
    v.c = contraction(v.n, e0);
    v.mu = std::max(v.A - v.q, 0.0) / (3 * G);
    v.F = param.M * (1 - v.x_ratio) - v.c;
    return v;
  }
  struct Derivative {
    double p = 0, q = 0, A = 0, g = 0;
    Stress4 a = Stress4::Zero();
  };
  Derivative derivative(const State& v, double dx, double dp_t, const Stress4& ds_t) const {
    Derivative d;
    d.p = dp_t - K * v.de * dx;
    d.q = param.M * ((v.x_ratio - 1) * d.p + v.p * dx);
    d.a = ds_t - d.p * e0;
    d.A = contraction(v.n, d.a);
    const double dc = v.A > 0 ? (1.5 * contraction(e0, d.a) - v.c * d.A) / v.A : 0;
    const double dF = -param.M * (dx - d.p / v.p) - dc;
    d.g = (v.mu > 0 ? (d.A - d.q) / (3 * G) * v.F : 0) + v.mu * dF - v.de * dx;
    return d;
  }
  static double misfit(const State& v) { return v.mu * v.F - v.e; }
  ValueAndSlope flow_rule(double x) const {
    const State v = state(x);
    if (v.p < kApexPressure || (v.mu == 0 && v.e == 0)) return {-1, 0};
    return {misfit(v), derivative(v, 1, 0, Stress4::Zero()).g};
  }

  double vertex() const {
    auto h = [&](double x) {
      const ValueAndSlope e = evolution.at(x);
      return ValueAndSlope{p_t - K * e.value - std::exp(x), -K * e.slope - std::exp(x)};
    };
    double lo, hi;
    if (evolution.viscid) {
      hi = std::log(p_t);
      double width = 1;
      for (lo = hi - width; h(lo).value <= 0; lo = hi - width) width *= 2;
    } else {
      const double p_p = std::exp(evolution.x_p);
      hi = std::max(evolution.x_p, std::log(std::max(p_t, kApexPressure)));
      lo = evolution.x_p - (std::max(-p_t, 0.0) + p_p) / (K * evolution.MD);
    }
    if (h(hi).value >= 0) return hi;
    return bracketed_root(h, lo, hi);
  }
  double upper_end() const {
    if (!evolution.viscid) return evolution.x_p + (p_t - kApexPressure) / (K * evolution.MD);
    const double past_critical = std::log(p_t) + 2 + norm(e0) / param.M;
    auto h = [&](double x) {
      const ValueAndSlope e = evolution.at(x);
      return ValueAndSlope{p_t - K * e.value - kApexPressure, -K * e.slope};
    };
    if (h(past_critical).value >= 0) return past_critical;
    return bracketed_root(h, vertex(), past_critical);
  }

  bool elastic() const {
    if (p_t <= kApexPressure) return false;
    const Stress4 a = s_t - p_t * e0;
    const double A = norm(a), x = std::log(p_t) + A / (param.M * p_t);
    if (!evolution.viscid) return x <= evolution.x_p + kYieldTolerance;
    const double c = A > kNoDirection * p_t ? 1.5 * contraction(a, e0) / A : 0;
    return evolution.at(x).value <= kNegligibleCreep && param.M - c - A / p_t >= 0;
  }
};

Return make_return(const SekiguchiOhtaParameters& p, const Stress4& sigma_n, double p_p_n, const Stress4& trial,
                   double dt, double E) {
  Return r{p, {}, E / (3 * (1 - 2 * p.nu_ur)), E / (2 * (1 + p.nu_ur)), pressure(trial), trial, eta_0(p)};
  r.s_t += r.p_t * kUnit;
  Evolution& ev = r.evolution;
  ev.MD = p.lambda_star - p.kappa_star;
  ev.x_p = std::log(p_p_n);
  ev.viscid = p.alpha_star > 0;
  ev.timeless = !(dt > 0);
  if (!ev.viscid || ev.timeless) return r;
  ev.alpha = p.alpha_star;
  ev.ln_time = std::log(p.reference_rate * dt / p.alpha_star);
  ev.x_0 = std::log(std::max(sekiguchi_ohta_equivalent_pressure(p, sigma_n), kApexPressure));
  return r;
}

SekiguchiOhtaUpdate update_at_modulus(const SekiguchiOhtaParameters& p, const Stress4& sigma_n, double p_p_n,
                                      const Strain4& d_eps, double dt, double E) {
  const Tangent4 De = elastic_matrix(E, p.nu_ur);
  const Stress4 trial = sigma_n + De * d_eps;
  const Return r = make_return(p, sigma_n, p_p_n, trial, dt, E);
  const double MD = r.evolution.MD;
  SekiguchiOhtaUpdate out;
  out.p_p = p_p_n;
  if (r.elastic()) {
    out.sigma = trial;
    out.D = De;
    return out;
  }
  auto at_origin = [&] {
    out.sigma = Stress4::Zero();
    out.D = Tangent4::Zero();
    if (!r.evolution.viscid) out.p_p = p_p_n * std::exp(std::min(r.p_t, 0.0) / (r.K * MD));
    out.status = SekiguchiOhtaStatus::TensionCutOff;
    return out;
  };
  if (r.evolution.viscid && r.p_t <= kApexPressure) return at_origin();
  const double x_v = r.vertex();
  const Return::State v = r.state(x_v);
  if (v.p <= kApexPressure) return at_origin();
  const bool vertex = Return::misfit(v) <= 0;
  Return::State end = v;
  if (!vertex) {
    const double x_end = r.upper_end();
    if (x_end <= x_v || Return::misfit(r.state(x_end)) > 0) return at_origin();
    end = r.state(bracketed_root([&](double x) { return r.flow_rule(x); }, x_v, x_end));
  }
  out.vertex = vertex;
  const double ratio = vertex ? 0 : end.q / end.A;
  out.sigma = end.p * r.e0 + ratio * end.a - end.p * kUnit;
  out.p_p = p_p_n * std::exp(end.e / MD);
  out.status = r.evolution.viscid && end.x < std::log(out.p_p) ? SekiguchiOhtaStatus::Elastic : SekiguchiOhtaStatus::Yield;
  if (r.evolution.viscid && !vertex && end.F <= kCriticalTolerance * p.M) out.status = SekiguchiOhtaStatus::CriticalState;
  const double slope = vertex ? 0 : r.derivative(end, 1, 0, Stress4::Zero()).g;
  for (int k = 0; k < 4; ++k) {
    const double dp_t = k < 3 ? -r.K : 0;
    const Stress4 ds_t = De.col(k) + dp_t * kUnit;
    if (vertex) {
      const double dp = dp_t * end.p / (end.p + r.K * end.de);
      out.D.col(k) = dp * (r.e0 - kUnit);
      continue;
    }
    const double dx = -r.derivative(end, 0, dp_t, ds_t).g / slope;
    const Return::Derivative d = r.derivative(end, dx, dp_t, ds_t);
    out.D.col(k) = d.p * (r.e0 - kUnit) + (d.q - ratio * d.A) / end.A * end.a + ratio * d.a;
  }
  return out;
}

}

void validate_sekiguchi_ohta(const SekiguchiOhtaParameters& p) {
  if (!(p.kappa_star > 0)) throw Error("Sekiguchi-Ohta : l'indice de gonflement modifié kappa* doit être positif");
  if (!(p.lambda_star > p.kappa_star))
    throw Error("Sekiguchi-Ohta : l'indice de compression modifié lambda* doit dépasser kappa*");
  if (!(p.nu_ur >= 0 && p.nu_ur < 0.5)) throw Error("Sekiguchi-Ohta : nu_ur doit être compris dans [0 ; 0,5[");
  if (!(p.M > 0 && p.M < kSteepestCriticalState))
    throw Error("Sekiguchi-Ohta : la pente M de la ligne d'état critique doit être comprise dans ]0 ; 3[");
  if (!(p.K0_nc > 0 && p.K0_nc <= 1)) throw Error("Sekiguchi-Ohta : K0nc doit être compris dans ]0 ; 1]");
  if (!(consolidation_ratio(p) < p.M))
    throw Error("Sekiguchi-Ohta : l'état K0nc est à la rupture, 3 (1 - K0nc) / (1 + 2 K0nc) doit être inférieur à M");
  if (!(p.alpha_star >= 0 && p.alpha_star < p.lambda_star - p.kappa_star))
    throw Error("Sekiguchi-Ohta : le coefficient de compression secondaire alpha* doit être positif et inférieur à "
                "lambda* - kappa*");
  if (p.alpha_star > 0 && !(p.reference_rate > 0))
    throw Error("Sekiguchi-Ohta : la vitesse de déformation volumique de référence v0 doit être positive");
}

double sekiguchi_ohta_modulus(const SekiguchiOhtaParameters& p, const Stress4& sigma) {
  return 3 * (1 - 2 * p.nu_ur) * std::max(pressure(sigma), kMinimumPressure) / p.kappa_star;
}

double sekiguchi_ohta_equivalent_pressure(const SekiguchiOhtaParameters& p, const Stress4& sigma) {
  const double pr = pressure(sigma);
  if (!(pr > 0)) return 0;
  return pr * std::exp(std::min(norm(sigma + pr * kUnit - pr * eta_0(p)) / (p.M * pr), kMaxExponent));
}

SekiguchiOhtaUpdate sekiguchi_ohta_update(const SekiguchiOhtaParameters& p, const Stress4& sigma_n, double p_p_n,
                                          const Strain4& d_eps, double dt) {
  const double p_p = std::max(p_p_n, kMinimumPressure);
  return midpoint_modulus_update<SekiguchiOhtaUpdate>(
      [&](double E) { return update_at_modulus(p, sigma_n, p_p, d_eps, dt, E); },
      [&](const Stress4& sigma) {
        return sekiguchi_ohta_modulus(p, (1 - kStiffnessTheta) * sigma_n + kStiffnessTheta * sigma);
      },
      sigma_n, kMinimumPressure, "Sekiguchi-Ohta");
}

}
