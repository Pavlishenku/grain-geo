#include "grain/geo/hoek_brown.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <vector>

#include "grain/core.h"
#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/principal_return.h"

namespace grain::geo {

namespace {

using Vec3 = Eigen::Vector3d;

constexpr int kMaxActive = 3;

enum Surface { kFaceAC, kFaceAB, kFaceBC, kTensionA, kTensionB, kTensionC, kSurfaceCount };

constexpr double kGsiFull = 100;
constexpr double kGsiScaleA = 15;
constexpr double kHalfPi = std::numbers::pi / 2;
constexpr const char* kNoSofteningReturn =
    "Hoek-Brown : l'adoucissement est plus raide que la décharge élastique ; augmentez la déformation plastique eta_r de la "
    "résistance résiduelle";
constexpr int kBisections = 100;

bool is_tension(int k) { return k >= kTensionA; }

double dilatancy_at(double sigma_psi, double psi_max, double sigma_t, double s_i) {
  if (s_i < -sigma_psi) return 0;
  if (s_i <= 0) return psi_max * (1 + s_i / sigma_psi);
  if (s_i <= sigma_t) return psi_max + s_i / sigma_t * (kHalfPi - psi_max);
  return kHalfPi;
}

double softened_part(const HoekBrownSoftening& q, double eta) { return std::clamp(eta / q.eta_r, 0.0, 1.0); }

double between(double peak, double residual, double x) { return peak + x * (residual - peak); }

struct Step : PrincipalReturnStep {
  const HoekBrownParameters* param = nullptr;
  HoekBrownConstants k;
  double psi_max = 0;

  std::vector<int> surfaces_in_use() const override {
    return {kFaceAC, kFaceAB, kFaceBC, kTensionA, kTensionB, kTensionC};
  }
  bool checked_at_end(int s) const override { return s == kFaceAC || s == kTensionA; }
  double value(int s, const Vec3& sig, const HardeningVector& kappa) const override {
    if (!param->softening) return value_with(k, s, sig);
    return value_with(hoek_brown_constants(*param, kappa(0)), s, sig);
  }
  double value_with(const HoekBrownConstants& k, int s, const Vec3& sig) const {
    if (is_tension(s)) return sig(s - kTensionA) - k.sigma_t;
    const auto [i, j] = kPrincipalPairs[static_cast<std::size_t>(s)];
    const double tau = std::max(sig(i) - sig(j), 0.0);
    return sig(i) - k.sigma_t + param->sigma_ci / k.m_b * std::pow(tau / param->sigma_ci, 1 / k.a);
  }
  Vec3 flow(int s, const Vec3& sig) const override { return flow_with(psi_max, k.sigma_t, s, sig); }
  Vec3 hardened_flow(int s, const Vec3& sig, const HardeningVector& kappa) const override {
    if (!param->softening) return flow(s, sig);
    return flow_with(middle_dilatancy(kappa(0)), k.sigma_t, s, sig);
  }
  Vec3 flow_with(double psi, double sigma_t, int s, const Vec3& sig) const {
    if (is_tension(s)) return Vec3::Unit(s - kTensionA);
    const int i = kPrincipalPairs[static_cast<std::size_t>(s)][0];
    return pair_flow(s, std::sin(dilatancy_at(param->sigma_psi, psi, sigma_t, sig(i))));
  }
  double middle_dilatancy(double eta) const { return hoek_brown_dilatancy(*param, (kappa_n(0) + eta) / 2); }
  double shear(const std::vector<int>& active, const MultiplierVector& lambda, const Vec3& s, double psi) const {
    Vec3 plastic = Vec3::Zero();
    for (std::size_t i = 0; i < active.size(); ++i) plastic += lambda(static_cast<Eigen::Index>(i)) * flow_with(psi, k.sigma_t, active[i], s);
    return plastic.maxCoeff() - plastic.minCoeff();
  }
  HardeningVector end_hardening(const std::vector<int>& active, const MultiplierVector& lambda, const Vec3& s) const override {
    if (!param->softening) return kappa_n;
    const double first = kappa_n(0) + shear(active, lambda, s, psi_max);
    return HardeningVector::Constant(1, kappa_n(0) + shear(active, lambda, s, middle_dilatancy(first)));
  }
};

HoekBrownStatus status_of(const std::vector<int>& active) {
  return std::any_of(active.begin(), active.end(), is_tension) ? HoekBrownStatus::TensionApex
                                                               : HoekBrownStatus::Failure;
}

double unconfined_strength(double sigma_ci, const HoekBrownConstants& k) { return sigma_ci * std::pow(k.s, k.a); }

void validate_softening(const HoekBrownParameters& p, const HoekBrownSoftening& q) {
  if (!(q.eta_r > 0)) throw Error("Hoek-Brown : la déformation plastique eta_r de la résistance résiduelle doit être positive");
  if (q.GSI.has_value() == q.strength.has_value())
    throw Error("Hoek-Brown : l'adoucissement demande soit le GSI résiduel, soit les constantes m_b, s et a résiduelles");
  if (q.GSI && !(*q.GSI >= 0 && *q.GSI <= p.GSI)) throw Error("Hoek-Brown : le GSI résiduel doit être compris entre 0 et GSI");
  const HoekBrownConstants peak = hoek_brown_constants(p), last = hoek_brown_constants(p, q.eta_r);
  if (q.strength) {
    const HoekBrownSoftening::Strength& r = *q.strength;
    if (!(r.m_b > 0 && r.m_b <= peak.m_b)) throw Error("Hoek-Brown : la constante m_b résiduelle doit être positive et au plus celle du pic");
    if (!(r.s >= 0 && r.s <= peak.s)) throw Error("Hoek-Brown : la constante s résiduelle doit être comprise entre 0 et celle du pic");
    if (!(r.a >= peak.a && r.a <= 1)) throw Error("Hoek-Brown : l'exposant a résiduel doit être compris entre celui du pic et 1");
  }
  if (q.psi_max && !(*q.psi_max >= 0 && *q.psi_max <= p.psi_max))
    throw Error("Hoek-Brown : la dilatance résiduelle doit être comprise entre 0 et psi_max");
  if (q.length && !(*q.length > 0)) throw Error("Hoek-Brown : la longueur de référence de l'adoucissement doit être positive");
  const double G = p.E / (2 * (1 + p.nu));
  if (!(unconfined_strength(p.sigma_ci, peak) - unconfined_strength(p.sigma_ci, last) < 2 * G * q.eta_r)) throw Error(kNoSofteningReturn);
}

}

void validate_hoek_brown(const HoekBrownParameters& p) {
  if (!(p.E > 0)) throw Error("Hoek-Brown : le module E_rm doit être positif");
  if (!(p.nu >= 0 && p.nu < 0.5)) throw Error("Hoek-Brown : nu doit être compris dans [0 ; 0,5[");
  if (!(p.sigma_ci > 0)) throw Error("Hoek-Brown : la résistance en compression simple sigma_ci doit être positive");
  if (!(p.m_i > 0)) throw Error("Hoek-Brown : la constante m_i doit être positive");
  if (!(p.GSI >= 0 && p.GSI <= kGsiFull)) throw Error("Hoek-Brown : GSI doit être compris dans [0 ; 100]");
  if (!(p.D >= 0 && p.D <= 1)) throw Error("Hoek-Brown : le facteur de perturbation D doit être compris dans [0 ; 1]");
  if (!(p.psi_max >= 0 && p.psi_max < kHalfPi))
    throw Error("Hoek-Brown : l'angle de dilatance psi_max doit être compris dans [0 ; 90°[");
  if (!(p.sigma_psi > 0)) throw Error("Hoek-Brown : la contrainte sigma_psi doit être positive");
  if (p.softening) validate_softening(p, *p.softening);
}

HoekBrownConstants hoek_brown_constants(const HoekBrownParameters& p, double eta) {
  HoekBrownConstants k;
  const double x = p.softening ? softened_part(*p.softening, eta) : 0;
  const double GSI = p.softening && p.softening->GSI ? between(p.GSI, *p.softening->GSI, x) : p.GSI;
  k.m_b = p.m_i * std::exp((GSI - kGsiFull) / (28 - 14 * p.D));
  k.s = std::exp((GSI - kGsiFull) / (9 - 3 * p.D));
  k.a = 0.5 + (std::exp(-GSI / kGsiScaleA) - std::exp(-20.0 / 3)) / 6;
  if (p.softening && p.softening->strength) {
    const HoekBrownSoftening::Strength& r = *p.softening->strength;
    k.m_b = between(k.m_b, r.m_b, x), k.s = between(k.s, r.s, x), k.a = between(k.a, r.a, x);
  }
  k.sigma_t = k.s * p.sigma_ci / k.m_b;
  return k;
}

double hoek_diederichs_modulus(double E_i, double GSI, double D) {
  return E_i * (0.02 + (1 - D / 2) / (1 + std::exp((60 + 15 * D - GSI) / 11)));
}

double hoek_brown_dilatancy(const HoekBrownParameters& p, double eta) {
  if (!p.softening || !p.softening->psi_max) return p.psi_max;
  return between(p.psi_max, *p.softening->psi_max, softened_part(*p.softening, eta));
}

double mobilised_dilatancy(const HoekBrownParameters& p, const HoekBrownConstants& k, double s_i) {
  return dilatancy_at(p.sigma_psi, p.psi_max, k.sigma_t, s_i);
}

double hoek_brown_yield(const HoekBrownParameters& p, const Stress4& sigma) {
  const HoekBrownConstants k = hoek_brown_constants(p);
  const Vec3 s = principal_values(sigma);
  const double X = std::max(k.m_b * -s(0) / p.sigma_ci + k.s, 0.0);
  return s(0) - s(2) - p.sigma_ci * std::pow(X, k.a);
}

double hoek_brown_minor_limit(const HoekBrownParameters& p, double s_major) {
  const HoekBrownConstants k = hoek_brown_constants(p);
  return s_major - p.sigma_ci * std::pow(std::max(k.s - k.m_b * s_major / p.sigma_ci, 0.0), k.a);
}

double hoek_brown_major_limit(const HoekBrownParameters& p, double s_minor) {
  const HoekBrownConstants k = hoek_brown_constants(p);
  double lo = std::min(s_minor, k.sigma_t), hi = k.sigma_t;
  for (int it = 0; it < kBisections; ++it) {
    const double x = (lo + hi) / 2;
    if (x - s_minor - p.sigma_ci * std::pow(std::max(k.s - k.m_b * x / p.sigma_ci, 0.0), k.a) > 0) hi = x;
    else lo = x;
  }
  return (lo + hi) / 2;
}

HoekBrownUpdate hoek_brown_update(const HoekBrownParameters& p, const Stress4& sigma_n, const Strain4& d_eps, double eta_n) {
  const Tangent4 De = elastic_matrix(p.E, p.nu);
  const Stress4 trial = sigma_n + De * d_eps;
  const PrincipalStress tp = principal_decomposition(trial);
  const double G = p.E / (2 * (1 + p.nu));
  Step st;
  st.param = &p;
  st.k = hoek_brown_constants(p, eta_n);
  st.psi_max = hoek_brown_dilatancy(p, eta_n);
  st.modulus = p.E;
  st.Ep = principal_elasticity(p.E / (3 * (1 - 2 * p.nu)), G);
  st.s_trial = tp.s;
  st.kappa_n = HardeningVector::Constant(1, eta_n);
  st.scale = std::max({tp.s.cwiseAbs().maxCoeff(), st.k.sigma_t, p.sigma_ci * hoek_brown_constants(p).s});
  const std::optional<PrincipalReturn> r = principal_return(st, kMaxActive);
  if (!r) throw Error(p.softening ? kNoSofteningReturn : "Hoek-Brown : aucun ensemble de surfaces actives ne satisfait le retour plastique");
  HoekBrownUpdate out;
  out.eta = eta_n;
  if (r->elastic) {
    out.sigma = trial;
    out.D = De;
    return out;
  }
  out.sigma = stress_from_principal(r->s, tp.Q);
  out.D = tangent_from_principal(r->Dp, r->s, st.s_trial, tp.Q, G, kReturnTolerance * st.scale);
  out.status = status_of(r->active);
  if (p.softening) out.eta = r->kappa(0);
  return out;
}

}
