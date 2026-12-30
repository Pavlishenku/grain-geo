#include "grain/geo/concrete.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kHour = 3600, kDay = 86400;
constexpr double kEqualStresses = 1e-6;
constexpr double kLeastStrengthRatio = 0.005;
constexpr double kLeastResidual = 0.05;
constexpr double kLeastTension = 1e-4;
constexpr double kReleaseFactor = 2;
constexpr double kLinearCreepLimit = 0.45;
constexpr double kCreepGrowth = 1.5;
constexpr double kHardeningTolerance = 1e-12;
constexpr int kMostIterations = 200;
constexpr int kTurns = 6;
constexpr double kTangentStep = 1e-6;

using Strength = ConcreteParameters::Strength;

double ceb_fip_growth(double ratio, double t_hydr, double t) {
  if (ratio == 1) return 1;
  const double age = std::clamp(t, kHour, t_hydr);
  const double s = -std::log(ratio) / (std::sqrt(t_hydr / kDay) - 1);
  return std::exp(s * (1 - std::sqrt(t_hydr / age)));
}

constexpr std::array<double, 4> kClassAge{0.1 * kHour, 0.5 * kHour, 12 * kHour, 24 * kHour};
constexpr std::array<std::array<double, 4>, 3> kClassStrength{
    {{0.15e6, 0.23e6, 2.0e6, 3.5e6}, {0.35e6, 0.715e6, 5.5e6, 12.0e6}, {0.75e6, 1.65e6, 12.0e6, 28.5e6}}};

const std::array<double, 4>& class_strength(Strength strength) {
  return kClassStrength[static_cast<std::size_t>(static_cast<int>(strength) - 1)];
}

double class_strength_at(const ConcreteParameters& p, double t) {
  const std::array<double, 4>& f = class_strength(p.strength);
  if (t <= kClassAge.front()) return f.front();
  for (std::size_t i = 1; i < f.size(); ++i)
    if (t <= kClassAge[i]) {
      const double x = std::log(t / kClassAge[i - 1]) / std::log(kClassAge[i] / kClassAge[i - 1]);
      return f[i - 1] * std::pow(f[i] / f[i - 1], x);
    }
  const double b = -p.t_hydr / (p.t_hydr - kDay) * std::log(f.back() / p.f_c28) * kDay;
  return p.f_c28 * std::exp(b / p.t_hydr - b / std::min(t, p.t_hydr));
}

struct Section {
  double E = 0;
  double f_c = 0, f_t = 0;
  double eps_cp = 0, H_cf = 0, H_cu = 0, eps_tu = 0;
};

double confinement_slope(const ConcreteParameters& p, double eps_cp, double elastic) {
  const double s = std::sin(p.phi_max);
  return (p.a * (1 - s) * (eps_cp + elastic) - 2 * s * elastic) / (eps_cp * (1 - s / 3));
}

Section section_at(const ConcreteParameters& p, double L_eq, double t_start, double t_end) {
  Section out;
  const double E_end = concrete_modulus(p, t_end);
  out.E = (concrete_modulus(p, t_start) + E_end) / 2;
  out.f_c = concrete_compressive_strength(p, t_end) / p.gamma_fc;
  out.f_t = concrete_tensile_strength(p, t_end) / p.gamma_ft;
  out.eps_cp = concrete_peak_strain(p, t_end);
  const double softening = 2 * p.G_c28 / ((1 + p.f_cfn) * p.f_c28 * L_eq) / p.eps_cp_24h;
  const double release = kReleaseFactor * out.f_c / E_end / out.eps_cp;
  out.H_cf = 1 + std::max(softening, release * (1 - p.f_cfn));
  out.H_cu = out.H_cf + release * (p.f_cfn - p.f_cun);
  out.eps_tu = std::max(2 * p.G_t28 / ((1 + p.f_tun) * p.f_t28 * L_eq), kReleaseFactor * (1 - p.f_tun) * out.f_t / E_end);
  return out;
}

double normalised_compression(const ConcreteParameters& p, const Section& at, double H) {
  double y = p.f_cun;
  if (H <= 1)
    y = p.f_c0n + (1 - p.f_c0n) * (2 * H - H * H);
  else if (H <= at.H_cf)
    y = 1 + (p.f_cfn - 1) * (H - 1) / (at.H_cf - 1);
  else if (H < at.H_cu)
    y = p.f_cfn + (p.f_cun - p.f_cfn) * (H - at.H_cf) / (at.H_cu - at.H_cf);
  return std::max(y, kLeastResidual);
}

MohrCoulombParameters surface(const ConcreteParameters& p, const Section& at, double H_c, double H_t) {
  MohrCoulombParameters m;
  m.E = at.E, m.nu = p.nu;
  const double f_cy = at.f_c * normalised_compression(p, at, H_c);
  double sine = std::sin(p.phi_max);
  if (H_c < 1) {
    const double s_rot = at.f_c / 2 * (1 / sine - 1);
    sine = f_cy / (2 * s_rot + f_cy);
  }
  m.phi = std::asin(sine);
  m.psi = std::min(p.psi, m.phi);
  m.c = f_cy * (1 - sine) / (2 * std::cos(m.phi));
  m.tensile_strength = at.f_t * std::max(1 + (p.f_tun - 1) * std::min(H_t, 1.0), kLeastTension);
  return m;
}

double solve_hardening(const std::function<double(double)>& gap, double low) {
  double f_low = gap(low);
  if (f_low >= 0) return low;
  double width = std::max(-f_low, kHardeningTolerance), high = low + width, f_high = gap(high);
  for (int i = 0; f_high < 0; ++i) {
    if (i > kMostIterations) throw Error("béton : l'écrouissage ne converge pas ; réduisez le pas");
    low = high, f_low = f_high, width *= 2, high += width, f_high = gap(high);
  }
  int side = 0;
  for (int i = 0; i < kMostIterations && high - low > kHardeningTolerance * std::max(1.0, high); ++i) {
    const double x = (low * f_high - high * f_low) / (f_high - f_low);
    const double f = gap(x);
    if (f == 0) return x;
    if (f < 0) {
      low = x, f_low = f;
      if (side == -1) f_high /= 2;
      side = -1;
    } else {
      high = x, f_high = f;
      if (side == 1) f_low /= 2;
      side = 1;
    }
    if (std::fabs(f) < kHardeningTolerance * std::max(1.0, high)) return x;
  }
  return (low + high) / 2;
}

struct Growth {
  double value = 0;
  Eigen::RowVector4d slope = Eigen::RowVector4d::Zero();
};

Eigen::RowVector4d along(const Eigen::Vector3d& q) {
  return {q(0) * q(0), q(1) * q(1), q(2) * q(2), q(0) * q(1)};
}

class Step {
 public:
  Step(const ConcreteParameters& p, const Section& at, const ConcreteState& start, const Stress4& sigma,
       const Strain4& d_eps, double stiffness)
      : p_(p), at_(at), start_(start), sigma_(sigma), d_eps_(d_eps), stiffness_(stiffness),
        confinement_(confinement_slope(p, at.eps_cp, at.f_c / at.E)) {}

  MohrCoulombReturn stress(double H_c, double H_t) const {
    MohrCoulombParameters m = surface(p_, at_, H_c, H_t);
    m.E *= stiffness_;
    return mohr_coulomb_return(m, sigma_, d_eps_);
  }

  Growth compression(const MohrCoulombReturn& r) const {
    Growth g;
    Eigen::Index k = 0;
    const double strain = -r.shear_strain.minCoeff(&k);
    if (!(strain > 0)) return g;
    const Stress4& s = r.update.sigma;
    const double excess = (-(s(0) + s(1) + s(2)) - at_.f_c) / 3 / at_.f_c;
    const double factor = std::max(1 + confinement_ * excess, 1.0), eps = at_.eps_cp * factor;
    g.value = strain / eps;
    for (Eigen::Index j = 0; j < 3; ++j) g.slope -= r.d_shear(k, j) / eps * along(r.Q.col(j));
    if (factor > 1)
      g.slope += g.value / factor * confinement_ / (3 * at_.f_c) * r.update.D.topRows<3>().colwise().sum();
    return g;
  }

  Growth tension(const MohrCoulombReturn& r) const {
    Growth g;
    Eigen::Index k = 0;
    const double strain = r.tension_strain.maxCoeff(&k);
    if (!(strain > 0)) return g;
    g.value = strain / at_.eps_tu;
    for (Eigen::Index j = 0; j < 3; ++j) g.slope += r.d_tension(k, j) / at_.eps_tu * along(r.Q.col(j));
    return g;
  }

  void solve(double* H_c, double* H_t) const {
    const auto compressed = [&](double tension_state) {
      return solve_hardening([&](double x) { return x - start_.H_c - compression(stress(x, tension_state)).value; }, start_.H_c);
    };
    for (int i = 0; i < kTurns; ++i) {
      const double before_c = *H_c, before_t = *H_t;
      *H_c = compressed(*H_t);
      *H_t = solve_hardening([&](double x) { return x - start_.H_t - tension(stress(*H_c, x)).value; }, start_.H_t);
      const double moved = std::max(std::fabs(*H_c - before_c), std::fabs(*H_t - before_t));
      if (moved <= 10 * kHardeningTolerance * std::max({1.0, *H_c, *H_t})) return;
    }
    *H_t = solve_hardening([&](double x) { return x - start_.H_t - tension(stress(compressed(x), x)).value; }, start_.H_t);
    *H_c = compressed(*H_t);
  }

  Tangent4 tangent(const MohrCoulombReturn& r, double H_c, double H_t) const {
    const Growth c = compression(r), t = tension(r);
    if (c.value == 0 && t.value == 0) return r.update.D;
    const auto by = [&](double d_c, double d_t, double* g_c, double* g_t) -> Stress4 {
      const MohrCoulombReturn a = stress(H_c + d_c, H_t + d_t);
      const double h = d_c + d_t;
      *g_c = (compression(a).value - c.value) / h, *g_t = (tension(a).value - t.value) / h;
      return (a.update.sigma - r.update.sigma) / h;
    };
    Eigen::Matrix2d g = Eigen::Matrix2d::Zero();
    Eigen::Matrix<double, 4, 2> S = Eigen::Matrix<double, 4, 2>::Zero();
    if (c.value > 0) S.col(0) = by(kTangentStep, 0, &g(0, 0), &g(1, 0));
    if (t.value > 0) S.col(1) = by(0, kTangentStep, &g(0, 1), &g(1, 1));
    Eigen::Matrix<double, 2, 4> g_eps;
    g_eps << c.slope, t.slope;
    return r.update.D + S * (Eigen::Matrix2d::Identity() - g).inverse() * g_eps;
  }

 private:
  const ConcreteParameters& p_;
  const Section& at_;
  const ConcreteState& start_;
  const Stress4& sigma_;
  const Strain4& d_eps_;
  double stiffness_;
  double confinement_;
};

double creep_factor(const ConcreteParameters& p, const Stress4& sigma, const ConcreteState& at, double L_eq) {
  const double k = concrete_utilisation(p, sigma, at, L_eq).compression;
  return k > kLinearCreepLimit ? p.phi_cr * std::exp(kCreepGrowth * (k - kLinearCreepLimit)) : p.phi_cr;
}

Strain4 exchange_direction(const MohrCoulombReturn& r, double tolerance) {
  const Eigen::Vector3d s = principal_values(r.update.sigma);
  const auto between = [&](int i, int j) -> Strain4 {
    const Eigen::Vector3d a = r.Q.col(i), b = r.Q.col(j);
    return {a(0) * a(0) - b(0) * b(0), a(1) * a(1) - b(1) * b(1), a(2) * a(2) - b(2) * b(2), 2 * (a(0) * a(1) - b(0) * b(1))};
  };
  if (s(0) - s(1) <= tolerance) return between(0, 1);
  if (s(1) - s(2) <= tolerance) return between(1, 2);
  return Strain4::Zero();
}

void need(bool ok, const char* message) {
  if (!ok) throw Error(std::string("béton : ") + message);
}

}

ConcreteState started(const ConcreteParameters& p, const ConcreteState& state) {
  return state.initialised ? state : ConcreteState{true, p.initial_age, 0, 0, Stress4::Zero()};
}

void validate_concrete(const ConcreteParameters& p) {
  for (double x : {p.E_28, p.nu, p.f_c28, p.f_t28, p.f_c0n, p.f_cfn, p.f_cun, p.f_tun, p.G_c28, p.G_t28, p.phi_max, p.psi, p.a,
                   p.eps_cp_1h, p.eps_cp_8h, p.eps_cp_24h, p.t_hydr, p.E_ratio, p.f_c_ratio, p.phi_cr, p.t50_cr, p.eps_shr,
                   p.t50_shr, p.gamma_fc, p.gamma_ft, p.initial_age, p.L_eq.value_or(1)})
    need(std::isfinite(x), "un paramètre n'est pas un nombre fini");
  need(p.E_28 > 0, "le module E28 doit être positif");
  need(p.nu >= 0 && p.nu < 0.5, "nu doit être compris dans [0 ; 0,5[");
  need(p.f_c28 > 0 && p.f_t28 > 0, "les résistances fc,28 et ft,28 doivent être positives");
  need(p.f_t28 < p.f_c28, "la résistance à la traction ft,28 doit être inférieure à fc,28");
  need(p.phi_max > 0 && p.phi_max < kPi / 2, "phi_max doit être compris entre 0 et 90 degrés");
  need(p.f_t28 / p.gamma_ft <= p.f_c28 / p.gamma_fc / 2 * (1 / std::sin(p.phi_max) - 1),
       "la résistance à la traction dépasse le sommet du critère, fc / 2 (1 / sin phi_max - 1)");
  need(p.psi >= 0 && p.psi <= p.phi_max, "la dilatance psi doit être comprise entre 0 et phi_max");
  need(p.f_c0n > 0 && p.f_c0n <= 1, "fc0n doit être compris dans ]0 ; 1]");
  need(p.f_cfn >= 0 && p.f_cfn <= 1 && p.f_cun >= 0 && p.f_cun <= p.f_cfn, "il faut 0 <= fcun <= fcfn <= 1");
  need(p.f_tun >= 0 && p.f_tun <= 1, "ftun doit être compris dans [0 ; 1]");
  need(p.G_c28 > 0 && p.G_t28 > 0, "les énergies de rupture Gc,28 et Gt,28 doivent être positives");
  need(p.a >= 0, "a doit être positif ou nul");
  need(p.eps_cp_24h > 0 && p.eps_cp_8h >= p.eps_cp_24h && p.eps_cp_1h >= p.eps_cp_8h,
       "les déformations au pic doivent être positives et ne pas croître avec l'âge");
  need(p.t_hydr > kDay, "la durée d'hydratation doit dépasser un jour");
  need(p.E_ratio > 0 && p.E_ratio <= 1 && p.f_c_ratio > 0 && p.f_c_ratio <= 1,
       "les rapports E1/E28 et fc,1/fc,28 doivent être compris dans ]0 ; 1]");
  need(p.strength == Strength::CebFip || p.f_c28 >= class_strength(p.strength).back(),
       "fc,28 est inférieure à la résistance de la classe à 24 h");
  need(p.phi_cr >= 0 && (p.phi_cr == 0 || p.t50_cr > 0), "le fluage demande un facteur positif et une durée t50 positive");
  need(p.eps_shr >= 0 && (p.eps_shr == 0 || p.t50_shr > 0), "le retrait demande une valeur positive et une durée t50 positive");
  need(p.gamma_fc >= 1 && p.gamma_ft >= 1, "les facteurs de sécurité doivent être au moins égaux à 1");
  need(p.initial_age >= 0, "l'âge à la mise en place doit être positif ou nul");
  need(!p.L_eq || *p.L_eq > 0, "la longueur équivalente doit être positive");
}

double concrete_modulus(const ConcreteParameters& p, double t) { return p.E_28 * ceb_fip_growth(p.E_ratio, p.t_hydr, t); }

double concrete_compressive_strength(const ConcreteParameters& p, double t) {
  const double f =
      p.strength == Strength::CebFip ? p.f_c28 * ceb_fip_growth(p.f_c_ratio, p.t_hydr, t) : class_strength_at(p, t);
  return std::max(f, kLeastStrengthRatio * p.f_c28);
}

double concrete_tensile_strength(const ConcreteParameters& p, double t) {
  return p.f_t28 * concrete_compressive_strength(p, t) / p.f_c28;
}

double concrete_peak_strain(const ConcreteParameters& p, double t) {
  const double hours = std::clamp(t / kHour, 1.0, 24.0);
  if (hours <= 8) return p.eps_cp_1h + (p.eps_cp_8h - p.eps_cp_1h) * (hours - 1) / 7;
  return p.eps_cp_8h + (p.eps_cp_24h - p.eps_cp_8h) * (hours - 8) / 16;
}

double concrete_shrinkage(const ConcreteParameters& p, double t) {
  return p.eps_shr > 0 ? p.eps_shr * t / (t + p.t50_shr) : 0;
}

double concrete_confined_peak_strain(const ConcreteParameters& p, double t, double p_mean) {
  const double f_c = concrete_compressive_strength(p, t) / p.gamma_fc, eps = concrete_peak_strain(p, t);
  const double b = confinement_slope(p, eps, f_c / concrete_modulus(p, t));
  return eps * std::max(1 + b * (-p_mean - f_c / 3) / f_c, 1.0);
}

double concrete_equivalent_length(double area, int n_points) { return 2 * std::sqrt(area / (std::sqrt(3.0) * n_points)); }

ConcreteStrength concrete_strength(const ConcreteParameters& p, const ConcreteState& at, double L_eq) {
  const Section s = section_at(p, L_eq, at.age, at.age);
  return {s.f_c * normalised_compression(p, s, at.H_c), surface(p, s, at.H_c, at.H_t).tensile_strength};
}

MohrCoulombParameters concrete_surface(const ConcreteParameters& p, const ConcreteState& at, double L_eq) {
  return surface(p, section_at(p, L_eq, at.age, at.age), at.H_c, at.H_t);
}

ConcreteUtilisation concrete_utilisation(const ConcreteParameters& p, const Stress4& sigma, const ConcreteState& at,
                                         double L_eq) {
  const Eigen::Vector3d s = principal_values(sigma);
  const ConcreteStrength now = concrete_strength(p, at, L_eq);
  const double f = at.H_c > 1 ? now.compression : concrete_compressive_strength(p, at.age) / p.gamma_fc;
  const double s_rot = f / 2 * (1 / std::sin(p.phi_max) - 1);
  ConcreteUtilisation out;
  const double distance = s_rot - s(0);
  out.compression = distance > 0 ? s_rot * (s(0) - s(2)) / distance / (f * p.gamma_fc) : 1 / p.gamma_fc;
  out.tension = std::max(s(0), 0.0) / (now.tension * p.gamma_ft);
  return out;
}

ConcreteUpdate concrete_update(const ConcreteParameters& p, double L_eq, const Stress4& sigma_n,
                               const ConcreteState& state, const Strain4& d_eps, double dt) {
  ConcreteUpdate out;
  ConcreteState start = started(p, state);
  if (!state.initialised && p.phi_cr > 0) start.creep = creep_factor(p, sigma_n, start, L_eq) * sigma_n;
  const double t = start.age, t_end = t + dt;
  const Section at = section_at(p, L_eq, t, t_end);
  Strain4 d = d_eps;
  d.head<3>().array() += concrete_shrinkage(p, t_end) - concrete_shrinkage(p, t);

  const double phi = dt > 0 && p.phi_cr > 0 ? creep_factor(p, sigma_n, start, L_eq) : 0;
  const double theta = phi > 0 ? dt / (t_end + p.t50_cr) : 0;
  const double stiffness = 1 / (1 + theta * phi);
  const Stress4 sigma = stiffness * (sigma_n + theta * start.creep);

  const Step step(p, at, start, sigma, d, stiffness);
  double H_c = start.H_c, H_t = start.H_t;
  step.solve(&H_c, &H_t);
  const MohrCoulombReturn r = step.stress(H_c, H_t);
  out.sigma = r.update.sigma;
  out.D = step.tangent(r, H_c, H_t);
  out.status = r.update.status;
  if (out.status == PlasticStatus::MohrCoulomb && H_c < 1) out.status = PlasticStatus::ShearHardening;
  if (out.status != PlasticStatus::Elastic) out.exchange = exchange_direction(r, kEqualStresses * at.f_c);
  out.state = {true, t_end, H_c, H_t, start.creep + theta * (phi * out.sigma - start.creep)};
  return out;
}

}
