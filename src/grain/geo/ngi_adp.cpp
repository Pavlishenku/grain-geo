#include "grain/geo/ngi_adp.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "grain/core.h"

namespace grain::geo {

namespace {

const double kHalfSqrt3 = std::sqrt(3.0) / 2;
const Stress4 kVertical(-1.0 / 3, 2.0 / 3, -1.0 / 3, 0);
constexpr int kMaxIterations = 200;
constexpr double kRootTolerance = 1e-15;
constexpr double kAdmissibleStrain = 1e-12;

void require_valid(bool ok, const std::string& msg) {
  if (!ok) throw Error(msg);
}

struct Constants {
  double S = 0;
  double m = 0;
  double a_1 = 0;
  double R_A = 0, R_B = 0, R_C = 0, R_D = 0;
};

double corner_factor(const NgiAdpParameters& p) {
  return kHalfSqrt3 * (p.s_A + p.s_P) / (2 * p.s_C - p.s_A + p.s_P);
}

Constants constants(const NgiAdpParameters& p) {
  Constants k;
  k.S = (p.s_A + p.s_P) / 2;
  k.m = k.S / p.s_DSS;
  k.a_1 = (1 - std::cos(6 * std::acos(corner_factor(p)))) / 2;
  const double g_C = p.gamma_C - p.s_C / p.G, g_E = p.gamma_E - ngi_adp_extension_strength(p) / p.G;
  const double g_DSS = p.gamma_DSS - p.s_DSS / p.G;
  k.R_A = (g_E - g_C) / 2;
  k.R_B = (g_E + g_C) / 2;
  k.R_C = std::sqrt(g_E * g_C);
  k.R_D = g_DSS * k.R_B / k.R_C;
  return k;
}

struct Value {
  double v = 0;
  double d = 0;
};

Value rounding(const Constants& k, double omega) {
  const double phi = std::acos(std::clamp(1 - 2 * k.a_1 * omega, -1.0, 1.0));
  const double c = std::cos(phi / 6), s = std::sin(phi);
  return {c * c, s > 0 ? -k.a_1 / 3 * std::sin(phi / 3) / s : -k.a_1 / 9};
}

Value failure_strain(const Constants& k, double c) {
  const double B2 = k.R_B * k.R_B, C2 = k.R_C * k.R_C, D2 = k.R_D * k.R_D;
  const double root = std::sqrt((D2 - C2) * c * c + C2);
  const double n = k.R_B * k.R_D * root - D2 * k.R_A * c, d = B2 - (B2 - D2) * c * c;
  const double dn = k.R_B * k.R_D * (D2 - C2) * c / root - D2 * k.R_A, dd = -2 * (B2 - D2) * c;
  return {n / d, (dn - n / d * dd) / d};
}

struct Scalar {
  double v = 0;
  Stress4 g = Stress4::Zero();
};
struct Invariants {
  Scalar yield;
  Scalar failure;
  Scalar rate;
};

Invariants invariants(const Constants& k, const Stress4& h) {
  Invariants out;
  const double shear2 = h(3) * h(3);
  const double J2 = (h(0) * h(0) + h(1) * h(1) + h(2) * h(2)) / 2 + shear2;
  const double J3 = h(2) * (h(0) * h(1) - shear2);
  const Stress4 dJ2(h(0), h(1), h(2), 2 * h(3));
  const Stress4 dJ3(h(1) * h(2), h(0) * h(2), h(0) * h(1) - shear2, -2 * h(2) * h(3));
  const double R = std::sqrt(J2);
  const Value H = rounding(k, 27.0 / 4 * J3 * J3 / (J2 * J2 * J2));
  const Stress4 domega = 27.0 / 4 * J3 / (J2 * J2 * J2) * (2 * dJ3 - 3 * J3 / J2 * dJ2);
  const double root_H = std::sqrt(H.v);
  const Stress4 droot_H = H.d / (2 * root_H) * domega;
  out.yield = {root_H * R, R * droot_H + root_H / (2 * R) * dJ2};
  const Value gamma = failure_strain(k, std::clamp(kHalfSqrt3 * h(1) / R, -1.0, 1.0));
  Stress4 dcosine = -kHalfSqrt3 * h(1) / (2 * R * J2) * dJ2;
  dcosine(1) += kHalfSqrt3 / R;
  out.failure = {gamma.v, gamma.d * dcosine};
  const double Q = std::sqrt((h(0) * h(0) + h(1) * h(1) + h(2) * h(2)) / 2 + k.m * k.m * shear2);
  const Stress4 dQ = Stress4(h(0) / 2, h(1) / 2, h(2) / 2, k.m * k.m * h(3)) / Q;
  out.rate = {root_H * Q, Q * droot_H + root_H * dQ};
  return out;
}

template <class F>
double bracketed_root(F&& f, double lo, double hi, bool rising) {
  double x = hi;
  for (int it = 0; it < kMaxIterations; ++it) {
    const Value y = f(x);
    if (y.v == 0) return x;
    ((y.v > 0) == rising ? hi : lo) = x;
    if (hi - lo <= kRootTolerance * hi) return x;
    const double next = x - y.v / y.d;
    if (std::fabs(next - x) <= kRootTolerance * x) return x;
    x = next > lo && next < hi ? next : (lo + hi) / 2;
  }
  return x;
}

Value hardening(double z) {
  const double n = 1 + z * z;
  return {2 * z / n, 2 * (1 - z * z) / (n * n)};
}
double hardening_root(double kappa) { return kappa <= 0 ? 0 : (1 - std::sqrt(1 - kappa * kappa)) / kappa; }

Stress4 deviator(const Stress4& sigma) {
  const double mean = (sigma(0) + sigma(1) + sigma(2)) / 3;
  return {mean - sigma(0), mean - sigma(1), mean - sigma(2), -sigma(3)};
}

class Law {
 public:
  explicit Law(const NgiAdpParameters& p) : p_(p), k_(constants(p)) {}

  double alpha(double kappa) const { return (1 - kappa) * 2 * p_.tau_0 + kappa * dalpha_1(); }
  double dalpha() const { return dalpha_1() - 2 * p_.tau_0; }
  const Constants& k() const { return k_; }

  Stress4 modified(const Stress4& s, double kappa, double mu) const {
    Stress4 h = (s - alpha(kappa) * kVertical) / (1 + p_.G * mu);
    h(3) = k_.m * s(3) / (1 + p_.G * k_.m * k_.m * mu);
    return h;
  }
  Stress4 dmodified_dmu(const Stress4& h, double mu) const {
    Stress4 d = -p_.G / (1 + p_.G * mu) * h;
    d(3) = -p_.G * k_.m * k_.m / (1 + p_.G * k_.m * k_.m * mu) * h(3);
    return d;
  }

  double yield(const Stress4& s, double kappa) const {
    const Stress4 h = modified(s, kappa, 0);
    return (h.isZero(0) ? 0 : invariants(k_, h).yield.v) - kappa * k_.S;
  }

  double level(const Stress4& s) const {
    const double distance = (s - alpha(0) * kVertical).cwiseAbs().maxCoeff();
    if (distance <= kRootTolerance * k_.S) return 0;
    double hi = 1;
    while (yield(s, hi) > 0) hi *= 2;
    const auto f = [&](double kappa) {
      const Stress4 h = modified(s, kappa, 0);
      if (h.isZero(0)) return Value{-kappa * k_.S, -k_.S};
      const Scalar y = invariants(k_, h).yield;
      return Value{y.v - kappa * k_.S, -dalpha() * y.g.dot(kVertical) - k_.S};
    };
    return bracketed_root(f, 0, hi, false);
  }

  double plastic_strain(const Stress4& s, double kappa) const {
    if (kappa == 0) return 0;
    const double z = hardening_root(kappa);
    return z * z * failure_strain_at(s, kappa);
  }
  double failure_strain_at(const Stress4& s, double kappa) const {
    return invariants(k_, modified(s, kappa, 0)).failure.v;
  }

  double flow(const Stress4& s, double kappa) const {
    const double radius = kappa * k_.S, start = invariants(k_, modified(s, kappa, 0)).yield.v;
    if (start <= radius) return 0;
    const double hi = (start / (kHalfSqrt3 * radius) - 1) / (p_.G * std::min(1.0, k_.m * k_.m));
    const auto f = [&](double mu) {
      const Stress4 h = modified(s, kappa, mu);
      const Scalar y = invariants(k_, h).yield;
      return Value{y.v - radius, y.g.dot(dmodified_dmu(h, mu))};
    };
    return bracketed_root(f, 0, hi, false);
  }

  struct System {
    Eigen::Vector2d F;
    Eigen::Matrix2d J;
    Eigen::Matrix<double, 2, 4> by_trial;
    Stress4 h;
    Eigen::Matrix<double, 4, 2> h_by_unknown;
  };
  System system(const Stress4& s, double z, double mu, double gamma_p_n) const {
    System out;
    const Value kappa = hardening(z);
    out.h = modified(s, kappa.v, mu);
    const Invariants i = invariants(k_, out.h);
    out.F << i.yield.v - kappa.v * k_.S, z * z * i.failure.v - gamma_p_n - mu * i.rate.v;
    out.h_by_unknown.col(0) = -dalpha() * kappa.d / (1 + p_.G * mu) * kVertical;
    out.h_by_unknown.col(1) = dmodified_dmu(out.h, mu);
    Eigen::Matrix<double, 2, 4> by_h;
    by_h.row(0) = i.yield.g.transpose();
    by_h.row(1) = (z * z * i.failure.g - mu * i.rate.g).transpose();
    out.J = by_h * out.h_by_unknown;
    out.J(0, 0) -= kappa.d * k_.S;
    out.J(1, 0) += 2 * z * i.failure.v;
    out.J(1, 1) -= i.rate.v;
    out.by_trial = by_h * trial_factors(mu).asDiagonal();
    return out;
  }

  Stress4 trial_factors(double mu) const {
    const double f = 1 / (1 + p_.G * mu);
    return {f, f, f, k_.m / (1 + p_.G * k_.m * k_.m * mu)};
  }

 private:
  double dalpha_1() const { return p_.s_A - p_.s_P; }
  NgiAdpParameters p_;
  Constants k_;
};

struct Returned {
  Stress4 s;
  Tangent4 by_trial;
  double kappa = 0, gamma_p = 0;
};

Returned returned(const Law& law, const Stress4& s, double gamma_p_n, double level, bool perfectly_plastic) {
  const auto end_of = [&](double z, double mu, bool failure) {
    const Law::System y = law.system(s, z, mu, gamma_p_n);
    Eigen::Matrix<double, 2, 4> unknowns = Eigen::Matrix<double, 2, 4>::Zero();
    if (failure) unknowns.row(1) = -y.by_trial.row(0) / y.J(0, 1);
    else unknowns = -y.J.inverse() * y.by_trial;
    Returned r;
    const Value kappa = hardening(z);
    r.kappa = kappa.v;
    r.s = y.h + law.alpha(kappa.v) * kVertical;
    r.s(3) = y.h(3) / law.k().m;
    Tangent4 h = y.h_by_unknown * unknowns;
    h += law.trial_factors(mu).asDiagonal();
    h.row(3) /= law.k().m;
    r.by_trial = h + law.dalpha() * kappa.d * kVertical * unknowns.row(0);
    r.gamma_p = gamma_p_n + mu * invariants(law.k(), y.h).rate.v;
    return r;
  };
  const double end = std::min(level, 1.0);
  if (level >= 1) {
    const double mu = law.flow(s, 1);
    if (perfectly_plastic || law.system(s, 1, mu, gamma_p_n).F(1) <= 0) return end_of(1, mu, true);
  }
  const auto f = [&](double z) {
    const double mu = law.flow(s, hardening(z).v);
    const Law::System y = law.system(s, z, mu, gamma_p_n);
    return Value{y.F(1), y.J(1, 0) - y.J(1, 1) * y.J(0, 0) / y.J(0, 1)};
  };
  const double z = bracketed_root(f, 0, hardening_root(end), true);
  return end_of(z, law.flow(s, hardening(z).v), false);
}

}

double ngi_adp_extension_strength(const NgiAdpParameters& p) { return p.s_C - p.s_A + p.s_P; }

void validate_ngi_adp(const NgiAdpParameters& p) {
  const std::string who = "NGI-ADP : ";
  require_valid(p.G > 0 && std::isfinite(p.G), who + "le module G_ur doit être strictement positif");
  require_valid(p.nu > -1 && p.nu < 0.5, who + "coefficient de Poisson nu_u hors de ]-1, 0,5[");
  require_valid(p.s_A > 0 && std::isfinite(p.s_A), who + "la résistance active s_u^A doit être strictement positive");
  require_valid(p.s_P > 0 && p.s_P <= p.s_A, who + "le rapport s_u^P/s_u^A doit être dans ]0, 1]");
  require_valid(p.s_DSS > 0 && std::isfinite(p.s_DSS), who + "le rapport s_u^DSS/s_u^A doit être strictement positif");
  require_valid(p.s_C < p.s_A && 2 * p.s_C - p.s_A + p.s_P > 0 && corner_factor(p) <= 1,
                who + "le rapport s_u^C,TX/s_u^A doit être inférieur à 1 et au moins égal à (1 - r + (1 + r) racine(3)/2)/2, "
                      "r = s_u^P/s_u^A");
  const double s_E = ngi_adp_extension_strength(p);
  require_valid(p.tau_0 < p.s_C && p.tau_0 > -s_E,
                who + "la mobilisation en place tau_0/s_u^A doit être comprise entre les résistances en extension et en compression");
  const auto failure = [&](double gamma, double strength, const std::string& name) {
    require_valid(std::isfinite(gamma) && gamma > strength / p.G,
                  who + "la déformation de rupture " + name + " doit dépasser sa part élastique s_u/G_ur");
  };
  failure(p.gamma_C, p.s_C, "gamma_f^C");
  failure(p.gamma_E, s_E, "gamma_f^E");
  failure(p.gamma_DSS, p.s_DSS, "gamma_f^DSS");
}

double ngi_adp_stress_level(const NgiAdpParameters& p, const Stress4& sigma) { return Law(p).level(deviator(sigma)); }

double ngi_adp_plastic_strain(const NgiAdpParameters& p, const Stress4& sigma) {
  const Law law(p);
  const Stress4 s = deviator(sigma);
  const double kappa = law.level(s);
  return kappa < 1 ? law.plastic_strain(s, kappa) : law.failure_strain_at(s, kappa);
}

Stress4 ngi_adp_bounded(const NgiAdpParameters& p, const Stress4& sigma) {
  const Law law(p);
  const Stress4 s = deviator(sigma), s_0 = law.alpha(0) * kVertical;
  const double kappa = law.level(s);
  if (kappa <= 1) return sigma;
  const Stress4 change = s_0 + (s - s_0) / kappa - s;
  return sigma - change + change(1) * Stress4(1, 1, 1, 0);
}

NgiAdpUpdate ngi_adp_update(const NgiAdpParameters& p, const Stress4& sigma_n, double gamma_p_n, const Strain4& d_eps) {
  const Law law(p);
  const Tangent4 De = elastic_matrix(2 * p.G * (1 + p.nu), p.nu);
  const Stress4 trial = sigma_n + De * d_eps, s = deviator(trial);
  const bool perfect = p.perfectly_plastic;
  const double level = perfect ? (law.yield(s, 1) <= 0 ? 0 : 1) : law.level(s);
  NgiAdpUpdate out;
  out.sigma = trial;
  out.D = De;
  out.gamma_p = perfect ? gamma_p_n : std::max(gamma_p_n, ngi_adp_plastic_strain(p, sigma_n));
  if (level == 0) return out;
  if (!perfect && level <= 1) {
    const double gamma_f = law.failure_strain_at(s, level);
    if (law.plastic_strain(s, level) <= out.gamma_p + kAdmissibleStrain * gamma_f) {
      out.mobilisation = out.gamma_p >= gamma_f ? 1 : hardening(std::sqrt(out.gamma_p / gamma_f)).v;
      return out;
    }
  }
  const Returned r = returned(law, s, out.gamma_p, level, perfect);
  const double mean = (trial(0) + trial(1) + trial(2)) / 3;
  out.sigma = mean * Stress4(1, 1, 1, 0) - r.s;
  if (!perfect) out.gamma_p = r.gamma_p;
  out.mobilisation = r.kappa;
  out.status = r.kappa < 1 ? PlasticStatus::ShearHardening : PlasticStatus::MohrCoulomb;
  const Stress4 one(1, 1, 1, 0);
  const Tangent4 deviatoric = De - one * (one.transpose() * De) / 3;
  out.D = one * (one.transpose() * De) / 3 + r.by_trial * deviatoric;
  return out;
}

}
