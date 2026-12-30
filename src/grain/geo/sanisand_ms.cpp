#include "grain/geo/sanisand_ms.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {

namespace {

const double kSqrt2 = std::sqrt(2.0), kSqrt23 = std::sqrt(2.0 / 3), kSqrt32 = std::sqrt(1.5), kSqrt6 = std::sqrt(6.0);
const Deviator4 kIdentity(1, 1, 1, 0);

constexpr double kVoidModulus = 2.97;
constexpr double kPressureFloor = 100;
constexpr double kLeastReversalDistance = 1e-9;
constexpr double kLeastTurningDistance = 1e-3;
constexpr double kLargestExponent = 200;
constexpr double kTolerance = 1e-5;
constexpr double kYieldTolerance = 1e-9;
constexpr double kLeastSubstep = 1e-7;
constexpr double kLargestPressureChange = 0.1;
constexpr int kMostSubsteps = 200000;

double positive(double x) { return std::max(x, 0.0); }

struct Strain {
  double volumetric = 0;
  Deviator4 e = Deviator4::Zero();
  Strain operator*(double k) const { return {volumetric * k, e * k}; }
};
Strain strain_of(const Strain4& d) {
  const double v = -(d(0) + d(1) + d(2));
  return {v, Deviator4(-d(0) - v / 3, -d(1) - v / 3, -d(2) - v / 3, -d(3) / kSqrt2)};
}

struct Point {
  double p = 0, m_memory = 0, e = 0;
  Deviator4 s = Deviator4::Zero(), alpha = Deviator4::Zero(), alpha_memory = Deviator4::Zero();
  Deviator4 r() const { return s / p; }
};
Point added(const Point& a, const Point& d, double k = 1) {
  return {a.p + k * d.p, a.m_memory + k * d.m_memory, a.e + k * d.e, a.s + k * d.s, a.alpha + k * d.alpha,
          a.alpha_memory + k * d.alpha_memory};
}
Point mean(const Point& a, const Point& b) { return added(Point{a.p / 2, a.m_memory / 2, a.e / 2, a.s / 2, a.alpha / 2, a.alpha_memory / 2}, b, 0.5); }

struct Moduli {
  double K = 0, G = 0;
};
Moduli moduli(const SanisandMsParameters& par, double p, double e) {
  const double f = kVoidModulus - e, G = par.G_0 * par.p_atm * f * f / (1 + e) * std::sqrt(p / par.p_atm);
  return {2 * (1 + par.nu) / (3 * (1 - 2 * par.nu)) * G, G};
}

double lode_function(const SanisandMsParameters& par, double cos3) { return 2 * par.c / (1 + par.c - (1 - par.c) * cos3); }

double lode_cosine(const Deviator4& n) {
  const double xy2 = n(3) * n(3) / 2;
  const double cube = n(0) * n(0) * n(0) + n(1) * n(1) * n(1) + n(2) * n(2) * n(2) + 3 * xy2 * (n(0) + n(1));
  return std::clamp(kSqrt6 * cube, -1.0, 1.0);
}
Deviator4 square(const Deviator4& n) {
  const double xy2 = n(3) * n(3) / 2;
  return Deviator4(n(0) * n(0) + xy2, n(1) * n(1) + xy2, n(2) * n(2), n(3) * (n(0) + n(1))) - kIdentity / 3;
}

struct Surfaces {
  double bounding = 0, opposite_bounding = 0, dilatancy = 0, opposite_dilatancy = 0;
};
Surfaces surfaces(const SanisandMsParameters& par, double p, double e, double cos3) {
  const double psi = e - sanisand_ms_critical_void_ratio(par, p);
  const double g = lode_function(par, cos3), back = lode_function(par, -cos3);
  const double b = par.M * std::exp(-par.n_b * psi), d = par.M * std::exp(par.n_d * psi);
  return {g * b, back * b, g * d, back * d};
}

double shrinkage(const SanisandMsParameters& par, const Point& at, const Deviator4& r, const Deviator4& n) {
  const Deviator4 image = at.alpha_memory + kSqrt23 * at.m_memory * n;
  Deviator4 along = image - r;
  const double gap = along.norm();
  along = gap > kYieldTolerance ? Deviator4(along / gap) : n;
  const double x1 = along.dot(image - r), x2 = along.dot(r - at.alpha + kSqrt23 * par.m * n);
  const double x3 = 2 * kSqrt23 * at.m_memory * along.dot(n);
  return x3 > 0 ? positive(1 - (x1 + x2) / x3) : 0;
}

struct Flow {
  Moduli el;
  Deviator4 r, n, flow;
  double D = 0, K_p = 0;
  double h = 0;
  Deviator4 bounding;
  double denominator = 0;
};
Deviator4 normal(const Point& at) {
  const Deviator4 gap = at.r() - at.alpha;
  return gap.norm() > 0 ? Deviator4(gap / gap.norm()) : Deviator4(2 / kSqrt6, -1 / kSqrt6, -1 / kSqrt6, 0);
}
double hardening_base(const SanisandMsParameters& par, const Point& at) {
  return par.G_0 * par.h_0 * (1 - par.c_h * at.e) / std::sqrt(at.p / par.p_atm);
}
Flow flow(const SanisandMsParameters& par, const Point& at, const Deviator4& r_in) {
  Flow f;
  f.el = moduli(par, at.p, at.e);
  f.r = at.r(), f.n = normal(at);
  const double cos3 = lode_cosine(f.n), g = lode_function(par, cos3);
  const Surfaces on = surfaces(par, at.p, at.e, cos3);
  f.flow = (1 + 1.5 * (1 - par.c) / par.c * g * cos3) * f.n - 3 * kSqrt32 * (1 - par.c) / par.c * g * square(f.n);
  f.bounding = kSqrt23 * on.bounding * f.n;
  const double along = f.r.dot(f.n), reference = kSqrt23 * (on.bounding + on.opposite_bounding);
  const double axis = at.alpha_memory.dot(f.n), radius = kSqrt23 * at.m_memory;
  const double behind = radius - axis - kSqrt23 * on.opposite_dilatancy;
  f.D = par.A_0 * std::exp(std::min(par.beta * positive(behind) / reference, kLargestExponent)) * (kSqrt23 * on.dilatancy - along);
  const double memory = positive(axis + radius - along) / reference;
  const double reversal = std::max((f.r - r_in).dot(f.n), kLeastReversalDistance);
  f.h = hardening_base(par, at) / reversal * std::exp(std::min(par.mu_0 * std::sqrt(at.p / par.p_atm) * memory * memory, kLargestExponent));
  f.K_p = 2.0 / 3 * at.p * f.h * (kSqrt23 * on.bounding - along);
  f.denominator = f.K_p + 2 * f.el.G * f.n.dot(f.flow) - f.el.K * f.D * along;
  return f;
}

Point elastic_increment(const SanisandMsParameters& par, const Point& at, const Strain& de) {
  const Moduli el = moduli(par, at.p, at.e);
  Point d;
  d.p = el.K * de.volumetric;
  d.s = 2 * el.G * de.e;
  d.e = -(1 + par.e_in) * de.volumetric;
  return d;
}

Point plastic_increment(const SanisandMsParameters& par, const Point& at, const Deviator4& r_in, const Strain& de) {
  const Flow f = flow(par, at, r_in);
  const double loading = 2 * f.el.G * f.n.dot(de.e) - f.r.dot(f.n) * f.el.K * de.volumetric;
  const double L = f.denominator > 0 ? positive(loading) / f.denominator : 0;
  Point d;
  d.p = f.el.K * (de.volumetric - L * f.D);
  d.s = 2 * f.el.G * (de.e - L * f.flow);
  d.e = -(1 + par.e_in) * de.volumetric;
  d.alpha = 2.0 / 3 * L * f.h * (f.bounding - f.r);
  const Deviator4 image = at.alpha_memory + kSqrt23 * at.m_memory * f.n;
  const double shrink = at.m_memory * shrinkage(par, at, f.r, f.n) * positive(-f.D) / par.zeta;
  const Deviator4 to_bounding = f.bounding - image;
  const double distance = to_bounding.dot(f.n);
  const Deviator4 across = to_bounding - distance * f.n;
  const double base = hardening_base(par, at) / std::max((image - r_in).dot(f.n), kLeastReversalDistance);
  d.alpha_memory = L / 3 * (base * to_bounding + kSqrt32 * shrink * (f.n + across / std::max(distance, kLeastTurningDistance)));
  d.m_memory = kSqrt32 * d.alpha_memory.dot(f.n) - L * shrink;
  return d;
}

void restore_consistency(const SanisandMsParameters& par, Point* at) {
  const Deviator4 r = at->r(), n = normal(*at);
  at->alpha = r - kSqrt23 * par.m * n;
  const Deviator4 gap = r - at->alpha_memory;
  const double excess = gap.norm() - kSqrt23 * at->m_memory;
  if (excess > 0) {
    at->alpha_memory += excess / 2 / gap.norm() * gap;
    at->m_memory += excess / 2 / kSqrt23;
  }
}

bool beyond_yield(const SanisandMsParameters& par, const Point& at) {
  return (at.r() - at.alpha).norm() > kSqrt23 * par.m + kYieldTolerance;
}

double elastic_fraction(const SanisandMsParameters& par, const Point& from, const Point& d) {
  const Deviator4 A = from.s - from.p * from.alpha, B = d.s - d.p * from.alpha;
  const double k = 2.0 / 3 * par.m * par.m;
  const double a = B.squaredNorm() - k * d.p * d.p, b = A.dot(B) - k * from.p * d.p, c = A.squaredNorm() - k * from.p * from.p;
  if (!(a > 0)) return 0;
  return std::clamp((-b + std::sqrt(positive(b * b - a * c))) / a, 0.0, 1.0);
}

double local_error(const Point& a, const Point& b, const Point& at) {
  const double stress = std::max(std::fabs(a.p - b.p), (a.s - b.s).norm()) / at.p;
  const double axes = std::max((a.alpha - b.alpha).norm(), (a.alpha_memory - b.alpha_memory).norm());
  return std::max({stress, axes, std::fabs(a.m_memory - b.m_memory)}) / 2;
}

Point point_of(const SanisandMsState& st, const Stress4& sigma) {
  Point at;
  at.p = -(sigma(0) + sigma(1) + sigma(2)) / 3;
  at.s = Deviator4(-sigma(0) - at.p, -sigma(1) - at.p, -sigma(2) - at.p, -kSqrt2 * sigma(3));
  at.e = st.e, at.alpha = st.alpha, at.alpha_memory = st.alpha_memory, at.m_memory = st.m_memory;
  if (at.p < kPressureFloor) at.p = kPressureFloor, at.s = kPressureFloor * at.alpha;
  return at;
}
Stress4 kernel_stress(const Point& at) {
  return -Stress4(at.p + at.s(0), at.p + at.s(1), at.p + at.s(2), at.s(3) / kSqrt2);
}

Tangent4 tangent(const SanisandMsParameters& par, const Point& at, const Deviator4& r_in, bool plastic) {
  const Flow f = flow(par, at, r_in);
  Tangent4 D = Tangent4::Zero();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) D(i, j) = f.el.K + 2 * f.el.G * ((i == j ? 1 : 0) - 1.0 / 3);
  D(3, 3) = f.el.G;
  if (!plastic || !(f.denominator > 0)) return D;
  const auto voigt = [](const Deviator4& a) { return Eigen::Vector4d(a(0), a(1), a(2), a(3) / kSqrt2); };
  const Eigen::Vector4d loading = 2 * f.el.G * voigt(f.n) - f.r.dot(f.n) * f.el.K * kIdentity;
  return D - (2 * f.el.G * voigt(f.flow) + f.el.K * f.D * kIdentity) * loading.transpose() / f.denominator;
}

SanisandMsState started(const SanisandMsParameters& par, const Stress4& sigma, const SanisandMsState& state) {
  if (state.initialised) return state;
  SanisandMsState st = sanisand_ms_initial_state(par, sigma);
  if (state.e > 0) st.e = state.e;
  return st;
}

}

constexpr double kLeastExtensionRatio = 0.7;

void validate_sanisand_ms(const SanisandMsParameters& p) {
  const auto need = [](bool ok, const char* message) {
    if (!ok) throw Error(std::string("SANISAND-MS : ") + message);
  };
  need(p.G_0 > 0, "le coefficient de module de cisaillement G_0 doit être positif");
  need(p.nu >= 0 && p.nu < 0.5, "nu doit être compris dans [0 ; 0,5[");
  need(p.M > 0 && p.M < 3, "le rapport critique M doit être compris dans ]0 ; 3[");
  need(p.c >= kLeastExtensionRatio && p.c <= 1, "le rapport c des résistances en extension et en compression doit être compris dans [0,7 ; 1]");
  need(p.lambda_c >= 0, "la pente lambda_c de la ligne d'état critique ne peut être négative");
  need(p.xi > 0, "l'exposant xi de la ligne d'état critique doit être positif");
  need(p.e_in > 0 && p.e_in < 2, "l'indice des vides e_in doit être compris dans ]0 ; 2[");
  need(p.m > 0 && p.m <= 0.1, "l'ouverture m de la surface de charge doit être comprise dans ]0 ; 0,1]");
  need(p.h_0 > 0, "le paramètre d'écrouissage h_0 doit être positif");
  need(p.c_h * p.e_in < 1, "c_h e_in doit rester inférieur à 1");
  need(p.n_b >= 0 && p.n_d >= 0, "n_b et n_d ne peuvent être négatifs");
  need(p.A_0 >= 0, "la dilatance A_0 ne peut être négative");
  need(p.mu_0 >= 0, "le paramètre de rochet mu_0 ne peut être négatif");
  need(p.zeta > 0, "le paramètre zeta doit être positif");
  need(p.beta >= 0, "le paramètre beta ne peut être négatif");
  need(p.p_atm > 0, "la pression atmosphérique p_atm doit être positive");
}

double sanisand_ms_critical_void_ratio(const SanisandMsParameters& p, double pressure) {
  return p.e_0 - p.lambda_c * std::pow(pressure / p.p_atm, p.xi);
}

SanisandMsState sanisand_ms_initial_state(const SanisandMsParameters& par, const Stress4& sigma) {
  SanisandMsState st;
  st.initialised = true;
  st.e = par.e_in;
  const Point at = point_of(st, sigma);
  st.alpha = st.alpha_memory = st.r_in = at.r();
  st.m_memory = par.m;
  return st;
}

double sanisand_ms_shear_modulus(const SanisandMsParameters& p, const Stress4& sigma, const SanisandMsState& state) {
  const Point at = point_of(started(p, sigma, state), sigma);
  return moduli(p, at.p, at.e).G;
}
Tangent4 sanisand_ms_elastic_tangent(const SanisandMsParameters& p, const Stress4& sigma, const SanisandMsState& state) {
  const SanisandMsState st = started(p, sigma, state);
  return tangent(p, point_of(st, sigma), st.r_in, false);
}
double sanisand_ms_stress_level(const SanisandMsParameters& p, const Stress4& sigma, const SanisandMsState& state) {
  const Point at = point_of(started(p, sigma, state), sigma);
  const Deviator4 r = at.r();
  if (!(r.norm() > 0)) return 0;
  return r.norm() / (kSqrt23 * surfaces(p, at.p, at.e, lode_cosine(r / r.norm())).bounding);
}

SanisandMsUpdate sanisand_ms_update(const SanisandMsParameters& par, const Stress4& sigma_n, const SanisandMsState& state,
                                    const Strain4& d_eps) {
  SanisandMsUpdate out;
  out.state = started(par, sigma_n, state);
  Point at = point_of(out.state, sigma_n);
  Deviator4& r_in = out.state.r_in;
  const Strain total = strain_of(d_eps);
  double done = 0, size = 1;
  bool plastic = false, floor = false;
  bool on_yield = false;
  while (1 - done > kYieldTolerance) {
    if (++out.substeps > kMostSubsteps) throw Error("SANISAND-MS : l'intégration de la loi ne converge pas ; réduisez le pas");
    size = std::min(size, 1 - done);
    const Strain de = total * size;
    const Point first = elastic_increment(par, at, de);
    if (std::fabs(first.p) > kLargestPressureChange * at.p && size > kLeastSubstep) {
      size = std::max(0.9 * size * kLargestPressureChange * at.p / std::fabs(first.p), kLeastSubstep);
      continue;
    }
    Point guess = added(at, first);
    guess.p = std::max(guess.p, kPressureFloor);
    const Point elastic = mean(first, elastic_increment(par, guess, de));
    Point trial = added(at, elastic);
    floor = trial.p <= kPressureFloor;
    trial.p = std::max(trial.p, kPressureFloor);
    if (!beyond_yield(par, trial)) {
      const double error = local_error(first, elastic, at) * 2;
      const double factor = std::clamp(0.9 * std::sqrt(kTolerance / std::max(error, 1e-16)), 0.1, 2.0);
      if (error > kTolerance && size > kLeastSubstep) {
        size = std::max(size * factor, kLeastSubstep);
        continue;
      }
      at = trial;
      plastic = on_yield = false;
      done += size;
      size *= factor;
      continue;
    }
    const double fraction = on_yield ? 0 : elastic_fraction(par, at, elastic);
    on_yield = true;
    if (fraction > kYieldTolerance) {
      at = added(at, elastic, fraction);
      at.p = std::max(at.p, kPressureFloor);
      done += fraction * size;
      size *= 1 - fraction;
      continue;
    }
    if ((at.r() - r_in).dot(normal(at)) < 0) r_in = at.r();
    const Point euler = plastic_increment(par, at, r_in, de);
    guess = added(at, euler);
    guess.p = std::max(guess.p, kPressureFloor);
    const Point second = plastic_increment(par, guess, r_in, de);
    const double error = local_error(euler, second, at);
    const double factor = std::clamp(0.9 * std::sqrt(kTolerance / std::max(error, 1e-16)), 0.1, 2.0);
    if (error > kTolerance && size > kLeastSubstep) {
      size = std::max(size * factor, kLeastSubstep);
      continue;
    }
    at = added(at, mean(euler, second));
    at.p = std::max(at.p, kPressureFloor);
    restore_consistency(par, &at);
    plastic = true;
    on_yield = false;
    done += size;
    size *= factor;
  }
  out.sigma = kernel_stress(at);
  out.D = tangent(par, at, r_in, plastic);
  out.state.alpha = at.alpha, out.state.alpha_memory = at.alpha_memory, out.state.m_memory = at.m_memory, out.state.e = at.e;
  out.status = floor ? SanisandMsStatus::PressureFloor : plastic ? SanisandMsStatus::Plastic : SanisandMsStatus::Elastic;
  return out;
}

}
