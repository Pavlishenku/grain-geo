#include "grain/geo/hardening_soil.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>

#include "grain/core.h"
#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/principal_return.h"

namespace grain::geo {

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

constexpr double kHyperbolaContinuation = 0.5;
constexpr double kRoweThreshold = 0.75;
constexpr double kContractionDivisor = 10;
constexpr double kContractionExponent = 15;
constexpr double kSmallestDeviatorRatio = 1e-4;
constexpr double kOverlayStep = 1e-6;
constexpr double kOedometerStrain = 1e-7;
constexpr int kCalibrationIterations = 50;
constexpr double kCalibrationTolerance = 1e-10;

enum Surface {
  kShearAC,
  kShearAB,
  kShearBC,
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

bool is_shear(int k) { return k >= kShearAC && k <= kShearBC; }
bool is_failure(int k) { return k >= kFailureAC && k <= kFailureBC; }
bool is_tension(int k) { return k >= kTensionA && k <= kTensionC; }
bool is_cap(int k) { return k >= kCap && k <= kCapBC; }

bool has_small_strain(const HardeningSoilParameters& p) { return p.G0_ref > 0; }

double cohesion_term(const HardeningSoilParameters& p) {
  return p.c * std::cos(p.phi) / std::sin(p.phi);
}

HardeningVector kappa_of(const HardeningState& k) { return Eigen::Vector2d(k.gamma_p, k.p_p); }

struct Step : PrincipalReturnStep {
  const HardeningSoilModel* model = nullptr;
  HardeningState k_n;
  double sin_psi_m = 0, sin_psi = 0;
  double sigma_t = 0;
  double h_i = 1;

  std::vector<int> surfaces_in_use() const override;
  bool checked_at_end(int k) const override;
  double value(int k, const Vec3& s, const HardeningVector& kappa) const override;
  Vec3 flow(int k, const Vec3& s) const override;
  HardeningVector end_hardening(const std::vector<int>& active, const MultiplierVector& lambda, const Vec3& s) const override;
};

double hyperbola(double q, double q_f, double q_a) {
  const double q_star = q_f + kHyperbolaContinuation * (q_a - q_f);
  if (q <= q_star) return q / (1 - q / q_a);
  const double h = q_star / (1 - q_star / q_a), dh = 1 / ((1 - q_star / q_a) * (1 - q_star / q_a));
  return h + dh * (q - q_star);
}

double failure_deviator(const HardeningSoilParameters& p, double s_i) {
  const double sf = std::sin(p.phi);
  const double floor = kMinimumStressRatio * (p.c * std::cos(p.phi) + p.p_ref * sf);
  return std::max(2 * (p.c * std::cos(p.phi) - s_i * sf) / (1 - sf), floor);
}

double shear_hardening_function(const HardeningSoilModel& m, const Vec3& s, int pair, double gamma_p) {
  const HardeningSoilParameters& p = m.p;
  const double F = hardening_stiffness_factor(p, s(0));
  const double E_i = 2 * p.E50_ref * F / (2 - p.R_f), E_ur = p.Eur_ref * F;
  const auto [i, j] = kPrincipalPairs[static_cast<std::size_t>(pair)];
  const double q = s(i) - s(j);
  const double q_f = failure_deviator(p, s(i)), q_a = q_f / p.R_f;
  return 2 / E_i * hyperbola(q, q_f, q_a) - 2 * q / E_ur - gamma_p;
}

Vec3 cap_gradient(const HardeningSoilParameters& p, int k) { return cap_deviator_gradient(p.phi, k - kCap); }
double cap_pressure(const Vec3& s) { return std::max(mean_pressure(s), 0.0); }
double cap_radius(const HardeningSoilModel& m, const Vec3& s, int variant = kCap) {
  const double qt = cap_gradient(m.p, variant).dot(s), pm = cap_pressure(s);
  return std::sqrt(qt * qt / (m.alpha * m.alpha) + pm * pm);
}

double Step::value(int k, const Vec3& s, const HardeningVector& kappa) const {
  const HardeningSoilModel& m = *model;
  const HardeningSoilParameters& p = m.p;
  if (is_shear(k)) return modulus * shear_hardening_function(m, s, k - kShearAC, kappa(0));
  if (is_failure(k)) return mohr_coulomb_face(s, k - kFailureAC, p.c, p.phi);
  if (is_tension(k)) return s(k - kTensionA) - sigma_t;
  return cap_radius(m, s, k) - kappa(1);
}

Vec3 Step::flow(int k, const Vec3& s) const {
  if (is_shear(k)) return pair_flow(k - kShearAC, sin_psi_m);
  if (is_failure(k)) return pair_flow(k - kFailureAC, sin_psi);
  if (is_tension(k)) return Vec3::Unit(k - kTensionA);
  const double a2 = model->alpha * model->alpha;
  const double R = std::max(cap_radius(*model, s, k), std::numeric_limits<double>::min());
  const Vec3 dq = cap_gradient(model->p, k);
  const Vec3 dp = Vec3::Constant(-1.0 / 3);
  return (dq.dot(s) / a2 * dq + cap_pressure(s) * dp) / R;
}

double cap_hardening(const HardeningSoilModel& m, double p_p, double d_eps_v) {
  const HardeningSoilParameters& p = m.p;
  const double cc = cohesion_term(p), a = p.p_ref + cc;
  const double base = std::max(p_p + cc, kMinimumStressRatio * a);
  if (std::fabs(1 - p.m) < 1e-12) return base * std::exp(d_eps_v / (m.beta * a)) - cc;
  const double power = std::pow(base, 1 - p.m) + (1 - p.m) * d_eps_v / (m.beta * std::pow(a, p.m));
  return std::pow(std::max(power, 0.0), 1 / (1 - p.m)) - cc;
}

HardeningVector Step::end_hardening(const std::vector<int>& active, const MultiplierVector& lambda, const Vec3& s) const {
  HardeningState h = k_n;
  double d_eps_v = 0;
  bool cap = false;
  for (std::size_t a = 0; a < active.size(); ++a) {
    const int k = active[a];
    const double l = lambda(static_cast<Eigen::Index>(a));
    if (is_shear(k)) h.gamma_p += h_i * l;
    if (is_cap(k)) {
      d_eps_v -= l * flow(k, s).sum();
      cap = true;
    }
  }
  if (cap) h.p_p = cap_hardening(*model, k_n.p_p, h_i * d_eps_v);
  return kappa_of(h);
}

double contractive_dilatancy(double sin_phi_m, double sin_phi_cv) {
  const auto slope = [](double sin_phi) { return 6 * sin_phi / (3 - sin_phi); };
  const double M_c = slope(sin_phi_cv), M_d = slope(sin_phi_m);
  const double q = std::max((1 - sin_phi_cv) / sin_phi_cv * sin_phi_m / (1 - sin_phi_m), kSmallestDeviatorRatio);
  return (M_d - M_c * std::exp(std::log(M_c / M_d * q) / kContractionExponent)) / kContractionDivisor;
}

double small_strain_dilatancy(const HardeningSoilParameters& p, double sin_phi_m, bool cut_off) {
  const double sf = std::sin(p.phi), sp = std::sin(p.psi);
  const double sm = std::max(sin_phi_m, sf / (2 - sf)), sin_phi_cv = (sf - sp) / (1 - sf * sp);
  const double rowe = (sm - sin_phi_cv) / (1 - sm * sin_phi_cv);
  if (rowe >= 0) return cut_off ? 0 : rowe;
  return contractive_dilatancy(sm, sin_phi_cv);
}

double mobilised_dilatancy(const HardeningSoilParameters& p, const Vec3& s, const HardeningState& k) {
  const double sf = std::sin(p.phi), sp = std::sin(p.psi);
  if (sf <= 0) return 0;
  const bool cut_off = hardening_dilatancy_cut_off(p, k);
  if (cut_off && !has_small_strain(p)) return 0;
  const double denominator = 2 * cohesion_term(p) - s(0) - s(2);
  if (denominator <= 0) return 0;
  const double sin_phi_m = std::min((s(0) - s(2)) / denominator, sf);
  if (has_small_strain(p)) return small_strain_dilatancy(p, sin_phi_m, cut_off);
  if (sin_phi_m < kRoweThreshold * sf) return 0;
  if (sp <= 0) return sp;
  const double sin_phi_cv = (sf - sp) / (1 - sf * sp);
  return std::max((sin_phi_m - sin_phi_cv) / (1 - sin_phi_m * sin_phi_cv), 0.0);
}

double tension_limit(const HardeningSoilParameters& p) {
  MohrCoulombParameters mc;
  mc.c = p.c;
  mc.phi = p.phi;
  mc.psi = p.psi;
  mc.tensile_strength = p.tensile_strength;
  return mohr_coulomb_tension_limit(mc);
}

Step make_step(const HardeningSoilModel& m, const Stress4& sigma_n, const HardeningState& k_n, const Vec3& s_trial,
               double E_ur, double h_i = 1) {
  const HardeningSoilParameters& p = m.p;
  const Vec3 s_n = principal_values(sigma_n);
  Step st;
  st.model = &m;
  st.modulus = E_ur;
  const double G = E_ur / (2 * (1 + p.nu_ur)), K = E_ur / (3 * (1 - 2 * p.nu_ur));
  st.Ep = principal_elasticity(K, G);
  st.s_trial = s_trial;
  st.s_start = s_n;
  st.follow_set = true;
  st.k_n = k_n;
  st.kappa_n = kappa_of(k_n);
  st.sin_psi_m = mobilised_dilatancy(p, s_n, k_n);
  st.sin_psi = hardening_dilatancy_cut_off(p, k_n) ? 0 : std::sin(p.psi);
  st.sigma_t = tension_limit(p);
  st.h_i = h_i;
  st.scale = std::max({s_trial.cwiseAbs().maxCoeff(), p.c, p.p_ref * kMinimumStressRatio, k_n.p_p});
  return st;
}

std::vector<int> Step::surfaces_in_use() const {
  std::vector<int> all;
  for (int k = 0; k < kSurfaceCount; ++k) {
    if (is_cap(k) && !model->p.cap) continue;
    if (is_tension(k) && !std::isfinite(sigma_t)) continue;
    all.push_back(k);
  }
  return all;
}

bool Step::checked_at_end(int k) const { return k != kCapAB && k != kCapBC; }

HardeningStatus status_of(const std::vector<int>& active) {
  auto any = [&](bool (*pred)(int)) { return std::any_of(active.begin(), active.end(), pred); };
  if (any(is_tension)) return HardeningStatus::TensionCutOff;
  if (any(is_failure)) return HardeningStatus::MohrCoulomb;
  if (any(is_cap)) return HardeningStatus::Cap;
  return HardeningStatus::ShearHardening;
}

HardeningUpdate assemble_update(const Step& st, const PrincipalReturn& r, const Mat3& Q, double G) {
  HardeningUpdate out;
  out.sigma = stress_from_principal(r.s, Q);
  out.state = st.k_n;
  out.state.gamma_p = r.kappa(0);
  out.state.p_p = r.kappa(1);
  out.D = tangent_from_principal(r.Dp, r.s, st.s_trial, Q, G, kReturnTolerance * st.scale);
  return out;
}

std::optional<HardeningUpdate> update_on(const HardeningSoilModel& m, const Stress4& sigma_n, const HardeningState& k_n,
                                         const Strain4& d_eps, const std::vector<int>& active) {
  const HardeningSoilParameters& p = m.p;
  const double E_ur = p.Eur_ref * hardening_stiffness_factor(p, principal_values(sigma_n)(0));
  const Stress4 trial = sigma_n + elastic_matrix(E_ur, p.nu_ur) * d_eps;
  const PrincipalStress tp = principal_decomposition(trial);
  const Step st = make_step(m, sigma_n, k_n, tp.s, E_ur);
  const std::optional<PrincipalReturn> r = return_on(st, active);
  if (!r || (r->lambda.array() < 0).any()) return std::nullopt;
  return assemble_update(st, *r, tp.Q, E_ur / (2 * (1 + p.nu_ur)));
}

struct NormalState {
  Stress4 sigma;
  HardeningState k;
};
NormalState normal_state(const HardeningSoilModel& m) {
  NormalState ns;
  const double sy = -m.p.p_ref, sx = m.K0_nc * sy;
  ns.sigma << sx, sy, sx, 0;
  ns.k.gamma_p = hardening_shear_measure(m, ns.sigma);
  ns.k.p_p = hardening_cap_pressure(m, ns.sigma);
  return ns;
}

std::optional<Eigen::Vector2d> oedometer_misfit(HardeningSoilModel m, double alpha, double beta) {
  m.alpha = alpha;
  m.beta = beta;
  const NormalState ns = normal_state(m);
  Strain4 d_eps = Strain4::Zero();
  d_eps(1) = -kOedometerStrain * m.p.p_ref / m.p.Eoed_ref;
  const std::optional<HardeningUpdate> u = update_on(m, ns.sigma, ns.k, d_eps, {kShearAC, kShearBC, kCap, kCapAB});
  if (!u) return std::nullopt;
  return Eigen::Vector2d(u->D(0, 1) / u->D(1, 1) - m.K0_nc, u->D(1, 1) / m.p.Eoed_ref - 1);
}

void validate(const HardeningSoilParameters& p) {
  if (!(p.E50_ref > 0) || !(p.Eoed_ref > 0) || !(p.Eur_ref > 0))
    throw Error("Hardening Soil : les modules E50_ref, Eoed_ref et Eur_ref doivent être strictement positifs");
  if (!(p.m >= 0 && p.m <= 1)) throw Error("Hardening Soil : l'exposant m doit être compris entre 0 et 1");
  if (!(p.nu_ur >= 0 && p.nu_ur < 0.5)) throw Error("Hardening Soil : nu_ur doit être compris dans [0 ; 0,5[");
  if (!(p.p_ref > 0)) throw Error("Hardening Soil : la pression de référence p_ref doit être strictement positive");
  if (!(p.c >= 0) || !(p.phi >= 0 && p.phi < M_PI / 2))
    throw Error("Hardening Soil : la cohésion doit être positive et l'angle de frottement compris dans [0 ; 90°[");
  if (!(p.c > 0 || p.phi > 0)) throw Error("Hardening Soil : la cohésion et l'angle de frottement sont tous deux nuls");
  if (p.cap && !(p.phi > 0)) throw Error("Hardening Soil : le cap exige un angle de frottement strictement positif");
  if (!(p.psi <= p.phi)) throw Error("Hardening Soil : l'angle de dilatance ne peut dépasser l'angle de frottement");
  if (!(p.R_f > 0 && p.R_f < 1)) throw Error("Hardening Soil : le rapport de rupture R_f doit être compris dans ]0 ; 1[");
  if (!(p.Eur_ref > 2 * p.E50_ref / (2 - p.R_f)))
    throw Error("Hardening Soil : Eur_ref doit dépasser le module initial Ei_ref = 2 E50_ref / (2 - R_f)");
  if (!(p.K0_nc >= 0 && p.K0_nc < 1)) throw Error("Hardening Soil : K0nc doit être compris dans ]0 ; 1[");
  if (!(p.tensile_strength >= 0)) throw Error("Hardening Soil : la résistance à la traction doit être positive");
  if (!(p.e_init >= 0) || (p.e_init > 0 && !(p.e_max > p.e_init)))
    throw Error("Hardening Soil : l'indice des vides e_max doit dépasser e_init");
  if (!(p.G0_ref >= 0)) throw Error("HSsmall : le module G0_ref doit être positif");
  if (has_small_strain(p) && !(p.gamma_07 > 0))
    throw Error("HSsmall : la déformation de cisaillement gamma_07 doit être strictement positive");
  if (has_small_strain(p) && !(p.G0_ref > p.Eur_ref / (2 * (1 + p.nu_ur))))
    throw Error("HSsmall : G0_ref doit dépasser Gur_ref = Eur_ref / (2 (1 + nu_ur))");
}

}

double hardening_void_ratio(const HardeningSoilParameters& p, const HardeningState& k) {
  return p.e_init + (1 + p.e_init) * k.volumetric_strain;
}

double hardening_stiffness_factor(const HardeningSoilParameters& p, double s_A) {
  const double sf = std::sin(p.phi), cf = p.c * std::cos(p.phi);
  const double s3 = std::min(s_A, -kMinimumStressRatio * p.p_ref);
  return std::pow((cf - s3 * sf) / (cf + p.p_ref * sf), p.m);
}

double hardening_vibration_modulus(const HardeningSoilParameters& p, const Stress4& sigma) {
  const double ratio = has_small_strain(p) ? p.G0_ref / (p.Eur_ref / (2 * (1 + p.nu_ur))) : 1;
  return ratio * p.Eur_ref * hardening_stiffness_factor(p, principal_values(sigma)(0));
}

bool hardening_dilatancy_cut_off(const HardeningSoilParameters& p, const HardeningState& k) {
  return p.e_init > 0 && hardening_void_ratio(p, k) >= p.e_max;
}

double hardening_dilatancy(const HardeningSoilParameters& p, const Stress4& sigma, const HardeningState& k) {
  return mobilised_dilatancy(p, principal_values(sigma), k);
}

double hardening_cap_pressure(const HardeningSoilModel& m, const Stress4& sigma) {
  return cap_radius(m, principal_values(sigma));
}

double hardening_shear_measure(const HardeningSoilModel& m, const Stress4& sigma) {
  const Vec3 s = principal_values(sigma);
  double gamma = 0;
  for (int pair = 0; pair < 3; ++pair) gamma = std::max(gamma, shear_hardening_function(m, s, pair, 0));
  return gamma;
}

HardeningSoilModel hardening_soil_model(const HardeningSoilParameters& p) {
  validate(p);
  HardeningSoilModel m;
  m.p = p;
  m.K0_nc = p.K0_nc > 0 ? p.K0_nc : 1 - std::sin(p.phi);
  if (!p.cap) return m;
  const double K0 = m.K0_nc;
  const double Ks_ref = p.Eur_ref / (3 * (1 - 2 * p.nu_ur));
  const double ratio = p.Eur_ref / p.Eoed_ref * K0 / ((1 + 2 * K0) * (1 - 2 * p.nu_ur));
  Eigen::Vector2d x(std::log(3 * (1 - K0) / (1 + 2 * K0)), std::log(std::max(ratio - 1, 0.1) / Ks_ref));
  for (int it = 0; it < kCalibrationIterations; ++it) {
    const auto r = oedometer_misfit(m, std::exp(x(0)), std::exp(x(1)));
    if (!r) break;
    if (r->cwiseAbs().maxCoeff() < kCalibrationTolerance) {
      m.alpha = std::exp(x(0));
      m.beta = std::exp(x(1));
      return m;
    }
    Eigen::Matrix2d J;
    bool ok = true;
    for (int c = 0; c < 2; ++c) {
      Eigen::Vector2d xp = x;
      xp(c) += 1e-6;
      const auto rp = oedometer_misfit(m, std::exp(xp(0)), std::exp(xp(1)));
      if (!rp) ok = false;
      else J.col(c) = (*rp - *r) / 1e-6;
    }
    if (!ok) break;
    Eigen::Vector2d dx = J.fullPivLu().solve(-*r);
    const double big = dx.cwiseAbs().maxCoeff();
    if (big > 1) dx /= big;
    x += dx;
  }
  throw Error("Hardening Soil : les constantes internes alpha et beta ne reproduisent pas K0nc et Eoed_ref "
              "(paramètres E50_ref, Eoed_ref, Eur_ref et K0nc incompatibles)");
}

namespace {

struct Overlay {
  double ratio = 1, h_i = 1;
};
Overlay overlay_of(const HardeningSoilParameters& p, const SmallStrainStep& s) {
  const double E_i = 2 * p.E50_ref / (2 - p.R_f);
  return {s.stiffness, std::pow(s.G_m, 1 + p.Eur_ref / E_i)};
}
SmallStrainStep small_strain_of(const HardeningSoilParameters& p, const HardeningState& k_n, const Strain4& d_eps) {
  if (!has_small_strain(p)) return {};
  return small_strain_step({p.G0_ref / (p.Eur_ref / (2 * (1 + p.nu_ur))), p.gamma_07}, k_n.small_strain, d_eps);
}

HardeningUpdate update_at_modulus(const HardeningSoilModel& m, const Stress4& sigma_n, const HardeningState& k_n,
                                  const Strain4& d_eps, double E, double h_i, std::optional<PrincipalReturn>& last) {
  const HardeningSoilParameters& p = m.p;
  const double G = E / (2 * (1 + p.nu_ur));
  const Tangent4 De = elastic_matrix(E, p.nu_ur);
  const Stress4 trial = sigma_n + De * d_eps;
  const PrincipalStress tp = principal_decomposition(trial);
  Step st = make_step(m, sigma_n, k_n, tp.s, E, h_i);
  if (last) st.nearby = &*last;
  const double eps_v = k_n.volumetric_strain + d_eps(0) + d_eps(1) + d_eps(2);
  const std::optional<PrincipalReturn> r = principal_return(st, kMaxActiveSurfaces);
  if (!r) throw Error("Hardening Soil : aucun ensemble de surfaces actives ne satisfait le retour plastique");
  HardeningUpdate out;
  if (r->elastic) {
    out.sigma = trial;
    out.D = De;
    out.state = k_n;
  } else {
    out = assemble_update(st, *r, tp.Q, G);
    out.status = status_of(r->active);
  }
  out.state.volumetric_strain = eps_v;
  last = r;
  return out;
}

double modulus_at(const HardeningSoilParameters& p, const Stress4& sigma_n, const Stress4& sigma) {
  const Stress4 at = (1 - kStiffnessTheta) * sigma_n + kStiffnessTheta * sigma;
  return p.Eur_ref * hardening_stiffness_factor(p, principal_values(at)(0));
}

HardeningUpdate update_with(const HardeningSoilModel& m, const Stress4& sigma_n, const HardeningState& k_n,
                            const Strain4& d_eps, const Overlay& o) {
  const HardeningSoilParameters& p = m.p;
  std::optional<PrincipalReturn> last;
  return midpoint_modulus_update<HardeningUpdate>(
      [&](double E) { return update_at_modulus(m, sigma_n, k_n, d_eps, E, o.h_i, last); },
      [&](const Stress4& sigma) { return o.ratio * modulus_at(p, sigma_n, sigma); }, sigma_n,
      std::max(p.c, p.p_ref * kMinimumStressRatio), "Hardening Soil");
}

Tangent4 overlay_tangent(const HardeningSoilModel& m, const Stress4& sigma_n, const HardeningState& k_n,
                         const Strain4& d_eps, const Overlay& o, const HardeningUpdate& u) {
  const double step = kOverlayStep * d_eps.norm();
  Tangent4 D = Tangent4::Zero();
  if (!(step > 0)) return D;
  Eigen::Matrix<double, 1, 4> d_ratio, d_h;
  for (int c = 0; c < 4; ++c) {
    Strain4 a = d_eps, b = d_eps;
    a(c) += step, b(c) -= step;
    const Overlay oa = overlay_of(m.p, small_strain_of(m.p, k_n, a)), ob = overlay_of(m.p, small_strain_of(m.p, k_n, b));
    d_ratio(c) = std::log(oa.ratio / ob.ratio) / (2 * step);
    d_h(c) = std::log(oa.h_i / ob.h_i) / (2 * step);
  }
  if (!d_ratio.isZero(0))
    D += (update_with(m, sigma_n, k_n, d_eps, {o.ratio * (1 + kOverlayStep), o.h_i}).sigma - u.sigma) / kOverlayStep * d_ratio;
  if (!d_h.isZero(0) && u.status != HardeningStatus::Elastic)
    D += (update_with(m, sigma_n, k_n, d_eps, {o.ratio, o.h_i * (1 + kOverlayStep)}).sigma - u.sigma) / kOverlayStep * d_h;
  return D;
}

}

HardeningUpdate hardening_soil_update(const HardeningSoilModel& m, const Stress4& sigma_n, const HardeningState& k_n,
                                      const Strain4& d_eps) {
  const SmallStrainStep s = small_strain_of(m.p, k_n, d_eps);
  const Overlay o = has_small_strain(m.p) ? overlay_of(m.p, s) : Overlay{};
  HardeningUpdate u = update_with(m, sigma_n, k_n, d_eps, o);
  if (!has_small_strain(m.p)) return u;
  u.D += overlay_tangent(m, sigma_n, k_n, d_eps, o, u);
  u.state.small_strain = s.end;
  u.stiffness_ratio = o.ratio;
  return u;
}

}
