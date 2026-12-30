#include "grain/geo/soft_soil.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "grain/core.h"
#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/principal_return.h"

namespace grain::geo {

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

constexpr double kOedometerStrain = 1e-7;
constexpr double kOedometerStress = 100e3;
constexpr double kScanFactor = 1.02;
constexpr int kScanPoints = 200;
constexpr int kCalibrationIterations = 100;
constexpr double kCalibrationTolerance = 1e-10;
constexpr double kBracketTolerance = 1e-12;
constexpr double kNearlyConstant = 1e-6;

enum Surface {
  kFailureAC,
  kFailureAB,
  kFailureBC,
  kTensionA,
  kTensionB,
  kTensionC,
  kCap,
  kCapAB,
  kCapBC,
  kSurfaceCount
};

bool is_failure(int k) { return k >= kFailureAC && k <= kFailureBC; }
bool is_tension(int k) { return k >= kTensionA && k <= kTensionC; }
bool is_cap(int k) { return k >= kCap && k <= kCapBC; }

double cohesion_term(const SoftSoilParameters& p) {
  return p.c * std::cos(p.phi) / std::sin(p.phi);
}

double shifted_pressure(const SoftSoilParameters& p, const Vec3& s) {
  return std::max(mean_pressure(s) + cohesion_term(p), kMinimumPressure);
}

double equivalent_pressure(const SoftSoilModel& m, const Vec3& s, int k) {
  const double qt = cap_deviator_gradient(m.p.phi, k - kCap).dot(s);
  return qt * qt / (m.M * m.M * shifted_pressure(m.p, s)) + mean_pressure(s);
}

double cap_hardening(const SoftSoilParameters& p, double p_p, double d_eps_v) {
  return p_p * std::exp(-d_eps_v / (p.lambda_star - p.kappa_star));
}

double tension_limit(const SoftSoilParameters& p) {
  MohrCoulombParameters mc;
  mc.c = p.c;
  mc.phi = p.phi;
  mc.psi = p.psi;
  mc.tensile_strength = p.tensile_strength;
  return mohr_coulomb_tension_limit(mc);
}

double softplus(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

double log_mean_power(double q, double N) {
  const double d = 1 - q;
  if (d < kNearlyConstant) return -N * d / 2;
  return std::log(-std::expm1((N + 1) * std::log(std::max(q, std::numeric_limits<double>::min()))) / ((N + 1) * d));
}

double creep_strain(const SoftSoilParameters& p, double p_p_n, double p_0, double p_1, double dt) {
  p_0 = std::max(p_0, 0.0), p_1 = std::max(p_1, 0.0);
  const double largest = std::max(p_0, p_1);
  if (!(dt > 0 && largest > 0)) return 0;
  const double N = (p.lambda_star - p.kappa_star) / p.mu_star;
  return p.mu_star * softplus(std::log(dt / p.tau) + N * std::log(largest / p_p_n) +
                              log_mean_power(std::min(p_0, p_1) / largest, N));
}

struct Step : PrincipalReturnStep {
  const SoftSoilModel* model = nullptr;
  double sigma_t = 0;
  bool creep = false;
  double dt = 0;
  double p_eq_n = 0;

  std::vector<int> surfaces_in_use() const override {
    std::vector<int> all;
    for (int k = 0; k < kSurfaceCount; ++k)
      if (!is_tension(k) || std::isfinite(sigma_t)) all.push_back(k);
    return all;
  }
  bool checked_at_end(int k) const override { return k != kCapAB && k != kCapBC; }
  double value(int k, const Vec3& s, const HardeningVector& kappa) const override {
    const SoftSoilParameters& p = model->p;
    if (is_failure(k)) return mohr_coulomb_face(s, k - kFailureAC, p.c, p.phi);
    if (is_tension(k)) return s(k - kTensionA) - sigma_t;
    const double p_eq = equivalent_pressure(*model, s, k);
    if (!creep) return p_eq - kappa(0);
    return kappa_n(0) / (p.lambda_star - p.kappa_star) * (creep_strain(p, kappa_n(0), p_eq_n, p_eq, dt) - kappa(1));
  }
  Vec3 flow(int k, const Vec3& s) const override {
    const SoftSoilParameters& p = model->p;
    if (is_failure(k)) return pair_flow(k - kFailureAC, std::sin(p.psi));
    if (is_tension(k)) return Vec3::Unit(k - kTensionA);
    const Vec3 dq = cap_deviator_gradient(p.phi, k - kCap);
    const double qt = dq.dot(s), pa = shifted_pressure(p, s), M2 = model->M * model->M;
    return 2 * qt / (M2 * pa) * dq + (1 - qt * qt / (M2 * pa * pa)) * Vec3::Constant(-1.0 / 3);
  }
  HardeningVector end_hardening(const std::vector<int>& active, const MultiplierVector& lambda, const Vec3& s) const override {
    double d_eps_v = 0;
    bool cap = false;
    for (std::size_t a = 0; a < active.size(); ++a)
      if (is_cap(active[a])) {
        d_eps_v += lambda(static_cast<Eigen::Index>(a)) * flow(active[a], s).sum();
        cap = true;
      }
    HardeningVector kappa = kappa_n;
    if (cap) kappa << cap_hardening(model->p, kappa_n(0), d_eps_v), -d_eps_v;
    return kappa;
  }
};

Step make_step(const SoftSoilModel& m, const Stress4& sigma_n, double p_p_n, const Vec3& s_trial, double E,
               std::optional<double> dt = std::nullopt) {
  const SoftSoilParameters& p = m.p;
  Step st;
  st.creep = dt.has_value();
  st.dt = dt.value_or(0);
  st.model = &m;
  st.modulus = E;
  st.Ep = principal_elasticity(E / (3 * (1 - 2 * p.nu_ur)), E / (2 * (1 + p.nu_ur)));
  st.s_trial = s_trial;
  st.s_start = principal_values(sigma_n);
  st.follow_set = true;
  st.kappa_n = Eigen::Vector2d(p_p_n, 0);
  st.p_eq_n = equivalent_pressure(m, *st.s_start, kCap);
  st.sigma_t = tension_limit(p);
  st.scale = std::max({s_trial.cwiseAbs().maxCoeff(), p.c, kMinimumPressure, p_p_n});
  return st;
}

SoftSoilStatus status_of(const std::vector<int>& active) {
  auto any = [&](bool (*pred)(int)) { return std::any_of(active.begin(), active.end(), pred); };
  if (any(is_tension)) return SoftSoilStatus::TensionCutOff;
  if (any(is_failure)) return SoftSoilStatus::MohrCoulomb;
  return SoftSoilStatus::Cap;
}

SoftSoilUpdate assemble(const Step& st, const PrincipalReturn& r, const Mat3& Q, double G) {
  SoftSoilUpdate out;
  out.sigma = stress_from_principal(r.s, Q);
  out.p_p = r.kappa(0);
  out.D = tangent_from_principal(r.Dp, r.s, st.s_trial, Q, G, kReturnTolerance * st.scale);
  out.status = status_of(r.active);
  return out;
}

SoftSoilUpdate update_at_modulus(const SoftSoilModel& m, const Stress4& sigma_n, double p_p_n, const Strain4& d_eps,
                                 std::optional<double> dt, double E, std::optional<PrincipalReturn>& last) {
  const SoftSoilParameters& p = m.p;
  const Tangent4 De = elastic_matrix(E, p.nu_ur);
  const Stress4 trial = sigma_n + De * d_eps;
  const PrincipalStress tp = principal_decomposition(trial);
  Step st = make_step(m, sigma_n, p_p_n, tp.s, E, dt);
  if (last) st.nearby = &*last;
  const std::optional<PrincipalReturn> r = principal_return(st, kMaxActiveSurfaces);
  if (!r) throw Error("Soft Soil : aucun ensemble de surfaces actives ne satisfait le retour plastique");
  last = r;
  if (r->elastic) {
    SoftSoilUpdate out;
    out.sigma = trial;
    out.D = De;
    out.p_p = p_p_n;
    return out;
  }
  SoftSoilUpdate out = assemble(st, *r, tp.Q, E / (2 * (1 + p.nu_ur)));
  if (st.creep && out.status == SoftSoilStatus::Cap && equivalent_pressure(m, r->s, kCap) < out.p_p)
    out.status = SoftSoilStatus::Elastic;
  return out;
}

double modulus_at(const SoftSoilParameters& p, const Stress4& sigma_n, const Stress4& sigma) {
  return soft_soil_modulus(p, (1 - kStiffnessTheta) * sigma_n + kStiffnessTheta * sigma);
}

std::optional<double> oedometer_misfit(SoftSoilModel m, double M) {
  m.M = M;
  const double sy = -kOedometerStress, sx = m.K0_nc * sy;
  Stress4 sigma;
  sigma << sx, sy, sx, 0;
  const double p_p = soft_soil_cap_pressure(m, sigma);
  Strain4 d_eps = Strain4::Zero();
  d_eps(1) = -kOedometerStrain * m.p.kappa_star;
  const double E = soft_soil_modulus(m.p, sigma);
  const Tangent4 De = elastic_matrix(E, m.p.nu_ur);
  const PrincipalStress tp = principal_decomposition(sigma + De * d_eps);
  const Step st = make_step(m, sigma, p_p, tp.s, E);
  const std::optional<PrincipalReturn> r = return_on(st, {kCap, kCapAB});
  if (!r || (r->lambda.array() < 0).any()) return std::nullopt;
  const SoftSoilUpdate u = assemble(st, *r, tp.Q, E / (2 * (1 + m.p.nu_ur)));
  return u.D(0, 1) / u.D(1, 1) - m.K0_nc;
}

void validate(const SoftSoilParameters& p) {
  if (!(p.kappa_star > 0)) throw Error("Soft Soil : l'indice de gonflement modifié kappa* doit être positif");
  if (!(p.lambda_star > p.kappa_star))
    throw Error("Soft Soil : l'indice de compression modifié lambda* doit dépasser kappa*");
  if (!(p.nu_ur >= 0 && p.nu_ur < 0.5)) throw Error("Soft Soil : nu_ur doit être compris dans [0 ; 0,5[");
  if (!(p.phi > 0)) throw Error("Soft Soil : l'angle de frottement doit être positif (forme du cap)");
  if (!(p.c >= 0)) throw Error("Soft Soil : la cohésion doit être positive ou nulle");
  if (!(p.psi >= 0 && p.psi <= p.phi)) throw Error("Soft Soil : l'angle de dilatance doit être compris dans [0 ; phi]");
  if (!(p.K0_nc >= 0 && p.K0_nc < 1)) throw Error("Soft Soil : K0nc doit être compris dans ]0 ; 1[");
  if (!(p.mu_star >= 0 && p.mu_star < p.lambda_star - p.kappa_star))
    throw Error("Soft Soil Creep : l'indice de fluage modifié mu* doit être positif et inférieur à lambda* - kappa*");
  if (!(p.tau > 0)) throw Error("Soft Soil Creep : le temps de référence tau doit être positif");
  if (!(p.tensile_strength >= 0)) throw Error("Soft Soil : la résistance à la traction doit être positive");
}

}

double soft_soil_modulus(const SoftSoilParameters& p, const Stress4& sigma) {
  return 3 * (1 - 2 * p.nu_ur) * shifted_pressure(p, principal_values(sigma)) / p.kappa_star;
}

double soft_soil_cap_pressure(const SoftSoilModel& m, const Stress4& sigma) {
  return equivalent_pressure(m, principal_values(sigma), kCap);
}

SoftSoilModel soft_soil_model(const SoftSoilParameters& p) {
  validate(p);
  SoftSoilModel m;
  m.p = p;
  m.K0_nc = p.K0_nc > 0 ? p.K0_nc : 1 - std::sin(p.phi);
  SoftSoilModel fit = m;
  fit.p.c = 0;
  fit.p.tensile_strength = 0;
  const double eta = 3 * (1 - m.K0_nc) / (1 + 2 * m.K0_nc);
  double lo = 0, r_lo = 0;
  std::optional<double> M_hi;
  double r_hi = 0;
  for (int k = 1; k <= kScanPoints && !M_hi; ++k) {
    const double M = eta * std::pow(kScanFactor, k);
    const std::optional<double> r = oedometer_misfit(fit, M);
    if (!r) continue;
    if (*r > 0) {
      lo = M, r_lo = *r;
    } else if (lo > 0) {
      M_hi = M, r_hi = *r;
    }
  }
  if (M_hi) {
    double hi = *M_hi;
    int side = 0;
    for (int it = 0; it < kCalibrationIterations; ++it) {
      const double M = (lo * r_hi - hi * r_lo) / (r_hi - r_lo);
      const std::optional<double> r = oedometer_misfit(fit, M);
      if (!r) break;
      if (std::fabs(*r) < kCalibrationTolerance) {
        m.M = M;
        return m;
      }
      if (*r > 0) {
        lo = M, r_lo = *r;
        if (side == -1) r_hi /= 2;
        side = -1;
      } else {
        hi = M, r_hi = *r;
        if (side == 1) r_lo /= 2;
        side = 1;
      }
      if (hi - lo < kBracketTolerance * hi) {
        m.M = (lo + hi) / 2;
        return m;
      }
    }
  }
  throw Error("Soft Soil : la constante interne M ne reproduit pas K0nc (paramètres K0nc, nu_ur, lambda* et kappa* "
              "incompatibles)");
}

SoftSoilUpdate soft_soil_update(const SoftSoilModel& m, const Stress4& sigma_n, double p_p_n, const Strain4& d_eps,
                                double dt) {
  const std::optional<double> creep = m.p.mu_star > 0 ? std::optional<double>(dt) : std::nullopt;
  std::optional<PrincipalReturn> last;
  return midpoint_modulus_update<SoftSoilUpdate>(
      [&, p_p = std::max({p_p_n, cohesion_term(m.p), kMinimumPressure})](double E) { return update_at_modulus(m, sigma_n, p_p, d_eps, creep, E, last); },
      [&](const Stress4& sigma) { return modulus_at(m.p, sigma_n, sigma); }, sigma_n,
      std::max(m.p.c, kMinimumPressure), "Soft Soil");
}

}
