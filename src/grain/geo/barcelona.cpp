#include "grain/geo/barcelona.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <utility>

#include "grain/core.h"
#include "grain/geo/soft_soil.h"

namespace grain::geo {

namespace {

constexpr int kStrainComponents = 4;
constexpr int kSuction = 4, kFlow = 5, kMultiplier = 6, kVariables = 7;

constexpr double kRootTolerance = 1e-13;
constexpr double kYieldTolerance = 1e-13;
constexpr int kRootIterations = 200;
constexpr double kLargestLogGrowth = 100;
constexpr double kSmallExponent = 1e-5;

struct Dual {
  double v = 0;
  Eigen::Matrix<double, kVariables, 1> d = Eigen::Matrix<double, kVariables, 1>::Zero();
  Dual() = default;
  Dual(double value) : v(value) {}
  Dual(double value, int variable) : v(value) { d(variable) = 1; }
};
Dual with(double v, const Eigen::Matrix<double, kVariables, 1>& d) {
  Dual out(v);
  out.d = d;
  return out;
}
Dual operator+(const Dual& a, const Dual& b) { return with(a.v + b.v, a.d + b.d); }
Dual operator-(const Dual& a, const Dual& b) { return with(a.v - b.v, a.d - b.d); }
Dual operator*(const Dual& a, const Dual& b) { return with(a.v * b.v, a.v * b.d + b.v * a.d); }
Dual operator/(const Dual& a, const Dual& b) { return with(a.v / b.v, (a.d - a.v / b.v * b.d) / b.v); }
Dual exp(const Dual& a) { return with(std::exp(a.v), std::exp(a.v) * a.d); }
Dual log(const Dual& a) { return with(std::log(a.v), a.d / a.v); }

Dual growth(const Dual& t) {
  if (std::fabs(t.v) < kSmallExponent) return Dual(1) + t * Dual(0.5) + t * t * Dual(1.0 / 6);
  return (exp(t) - Dual(1)) / t;
}

template <class T>
T compressibility(const BarcelonaParameters& p, const T& s) {
  using std::exp;
  return T(p.lambda_0) * (T(1 - p.r) * exp(T(-p.beta) * s) + T(p.r));
}

struct Step {
  const BarcelonaParameters& par;
  const BarcelonaState& start;
  Stress4 sigma_n;
  double p_n = 0, p_b = 0;
  double s_n = 0;
  double alpha = 1;
  bool suction_governs = false;
};

struct Trial {
  Dual p, p_s, p_0, p_0_star;
  std::array<Dual, kStrainComponents> dev;
  Dual q2;
  Dual X;
  Dual e_p;
  Dual v;
  Dual slope;
  Dual f;
};

Trial trial_at(const Step& st, const std::array<Dual, kStrainComponents>& eps, const Dual& s, const Dual& x, const Dual& L) {
  const BarcelonaParameters& c = st.par;
  Trial t;
  const Dual e_v = Dual(-1) * (eps[0] + eps[1] + eps[2]);
  t.v = Dual(1 + st.start.e) * exp(Dual(-0.5) * e_v);
  const Dual shrinkage = Dual(c.kappa_s) / t.v * log((s + Dual(c.p_atm)) / Dual(st.s_n + c.p_atm));
  if (c.suction_increase)
    t.X = Dual(c.suction_increase->lambda_s - c.kappa_s) / t.v * log((s + Dual(c.p_atm)) / Dual(st.start.s_0 + c.p_atm));
  t.e_p = st.suction_governs ? t.X : x;
  const Dual z = t.v / Dual(c.kappa) * (e_v - shrinkage - t.e_p);
  const Dual rise = growth(z);
  t.p = Dual(st.p_n) + Dual(st.p_b) * z * rise;
  const Dual K = t.v * Dual(st.p_b / c.kappa) * rise;
  const Dual G = c.G > 0 ? Dual(c.G) : Dual(1.5 * (1 - 2 * c.nu) / (1 + c.nu)) * K;
  const double mean_n = st.sigma_n.head<3>().mean();
  const Dual mean = Dual(-1.0 / 3) * e_v, reduction = Dual(1) / (Dual(1) + Dual(6 * st.alpha) * G * L);
  for (std::size_t i = 0; i < 3; ++i)
    t.dev[i] = (Dual(st.sigma_n(static_cast<Eigen::Index>(i)) - mean_n) + Dual(2) * G * (eps[i] - mean)) * reduction;
  t.dev[3] = (Dual(st.sigma_n(3)) + G * eps[3]) * reduction;
  t.q2 = Dual(1.5) * (t.dev[0] * t.dev[0] + t.dev[1] * t.dev[1] + t.dev[2] * t.dev[2] + Dual(2) * t.dev[3] * t.dev[3]);
  t.p_0_star = Dual(st.start.p_0) * exp(t.v / Dual(c.lambda_0 - c.kappa) * t.e_p);
  t.p_0 = Dual(c.p_c) * exp(Dual(c.lambda_0 - c.kappa) / (compressibility(c, s) - Dual(c.kappa)) * log(t.p_0_star / Dual(c.p_c)));
  t.p_s = Dual(c.k) * s;
  const double M2 = c.M * c.M;
  t.slope = Dual(M2) * (Dual(2) * t.p + t.p_s - t.p_0);
  t.f = t.q2 - Dual(M2) * (t.p + t.p_s) * (t.p_0 - t.p);
  return t;
}

struct Bracket {
  double lo, hi;
};
double root(const std::function<std::pair<double, double>(double)>& f, Bracket b, bool rising, double start, double tolerance) {
  double x = start, last = b.hi - b.lo;
  for (int it = 0; it < kRootIterations; ++it) {
    const auto [value, slope] = f(x);
    if (std::fabs(value) <= tolerance) return x;
    ((value > 0) == rising ? b.hi : b.lo) = x;
    const double newton = x - value / slope;
    const bool take = newton > b.lo && newton < b.hi && std::fabs(newton - x) <= 0.5 * last;
    const double next = take ? newton : 0.5 * (b.lo + b.hi);
    last = std::fabs(next - x);
    if (last <= kRootTolerance * std::fabs(next)) return next;
    x = next;
  }
  return x;
}

struct Input {
  std::array<Dual, kStrainComponents> eps;
  Dual s;
};
Input input_of(const Strain4& d_eps, double s) {
  Input in;
  for (int i = 0; i < kStrainComponents; ++i) in.eps[static_cast<std::size_t>(i)] = Dual(d_eps(i), i);
  in.s = Dual(s, kSuction);
  return in;
}
Trial trial_at(const Step& st, const Input& in, double x, double L) {
  return trial_at(st, in.eps, in.s, Dual(x, kFlow), Dual(L, kMultiplier));
}

double flow_of(const Step& st, const Input& in, double L, double start) {
  if (L == 0) return 0;
  const auto h = [&](double x) {
    const Trial t = trial_at(st, in, x, L);
    return std::pair{x - L * t.slope.v, 1 - L * t.slope.d(kFlow)};
  };
  const double at_zero = h(0).first;
  if (at_zero == 0) return 0;
  Bracket b = at_zero < 0 ? Bracket{0, -at_zero} : Bracket{-at_zero, 0};
  const double x0 = start > b.lo && start < b.hi ? start : 0.0;
  return root(h, b, true, x0, 0.0);
}

struct Solution {
  double x = 0, L = 0;
};

double size_of(const Trial& t) {
  const double a = std::max(t.p_0.v + t.p_s.v, kMinimumPressure);
  return a * a;
}

Solution return_to_surface(const Step& st, const Input& in, double scale) {
  Solution at;
  double hi = 1 / (st.par.M * st.par.M * scale) * 1e-3;
  const auto f = [&](double L) {
    at.x = flow_of(st, in, L, at.x);
    const Trial t = trial_at(st, in, at.x, L);
    const double along = t.slope.v / (1 - L * t.slope.d(kFlow));
    const double size = size_of(t);
    return std::pair{t.f.v / size, (t.f.d(kMultiplier) + t.f.d(kFlow) * along) / size};
  };
  double lo = 0;
  while (f(hi).first > 0) lo = hi, hi *= 4;
  at.L = root(f, {lo, hi}, false, lo, kYieldTolerance);
  at.x = flow_of(st, in, at.L, at.x);
  return at;
}

Stress4 stress_of(const Trial& t) {
  Stress4 s;
  for (int i = 0; i < kStrainComponents; ++i) s(i) = t.dev[static_cast<std::size_t>(i)].v - (i < 3 ? t.p.v : 0.0);
  return s;
}

Eigen::Matrix<double, kStrainComponents, kFlow> derivatives(const Trial& t, const Solution& at, bool plastic) {
  Eigen::Matrix<double, kStrainComponents, kVariables> J;
  for (int i = 0; i < kStrainComponents; ++i) {
    J.row(i) = t.dev[static_cast<std::size_t>(i)].d.transpose();
    if (i < 3) J.row(i) -= t.p.d.transpose();
  }
  Eigen::Matrix<double, kStrainComponents, kFlow> out = J.leftCols<kFlow>();
  if (!plastic) return out;
  const Dual flow = Dual(at.x, kFlow) - Dual(at.L, kMultiplier) * t.slope;
  Eigen::Matrix<double, 2, kVariables> R;
  R.row(0) = flow.d.transpose();
  R.row(1) = t.f.d.transpose();
  for (int k = 0; k < 2; ++k) R.row(k) /= R.row(k).rightCols<2>().cwiseAbs().maxCoeff();
  Eigen::Matrix2d A = R.rightCols<2>();
  const double unit = A.col(1).cwiseAbs().maxCoeff();
  A.col(1) /= unit;
  Eigen::Matrix<double, 2, kFlow> y = -A.inverse() * R.leftCols<kFlow>();
  y.row(1) /= unit;
  return out + J.rightCols<2>() * y;
}

double mean_pressure_of(const Stress4& sigma) { return -sigma.head<3>().sum() / 3; }

}

void validate_barcelona(const BarcelonaParameters& p) {
  const auto require = [](bool ok, const char* message) {
    if (!ok) throw Error(std::string("modèle de Barcelone : ") + message);
  };
  require(p.kappa > 0, "l'indice de gonflement kappa doit être positif");
  require(p.lambda_0 > p.kappa, "l'indice de compression lambda(0) doit dépasser kappa");
  require(p.G >= 0, "le module de cisaillement G est négatif");
  require(p.G > 0 || (p.nu >= 0 && p.nu < 0.5), "nu doit être compris dans [0 ; 0,5[");
  require(p.M > 0 && p.M < 3, "la pente M de la ligne d'état critique doit être comprise dans ]0 ; 3[");
  require(p.r > 0 && p.r * p.lambda_0 > p.kappa, "r lambda(0) doit dépasser kappa");
  require(p.beta >= 0, "beta est négatif");
  require(p.p_c > 0, "la pression de référence p^c doit être positive");
  require(p.k >= 0, "k est négatif");
  require(p.kappa_s >= 0, "kappa_s est négatif");
  require(p.p_atm > 0, "la pression atmosphérique doit être positive");
  require(!p.alpha || *p.alpha > 0, "alpha doit être positif");
  if (!p.suction_increase) return;
  require(p.suction_increase->lambda_s > p.kappa_s, "lambda_s doit dépasser kappa_s");
  require(p.suction_increase->s_0 >= 0, "la succion maximale s_0 est négative");
}

double barcelona_compressibility(const BarcelonaParameters& p, double s) { return compressibility(p, s); }

double barcelona_flow_coefficient(const BarcelonaParameters& p) {
  if (p.alpha) return *p.alpha;
  return p.M * (p.M - 9) * (p.M - 3) / (9 * (6 - p.M)) / (1 - p.kappa / p.lambda_0);
}

double barcelona_yield_pressure(const BarcelonaParameters& p, double p_0_star, double s) {
  return p.p_c * std::pow(p_0_star / p.p_c, (p.lambda_0 - p.kappa) / (barcelona_compressibility(p, s) - p.kappa));
}

double barcelona_saturated_pressure(const BarcelonaParameters& p, double p_0, double s) {
  return p.p_c * std::pow(p_0 / p.p_c, (barcelona_compressibility(p, s) - p.kappa) / (p.lambda_0 - p.kappa));
}

double barcelona_equivalent_pressure(const BarcelonaParameters& p, const Stress4& sigma, double s) {
  const double mean = mean_pressure_of(sigma);
  const Stress4 dev = sigma + mean * Stress4(1, 1, 1, 0);
  const double q2 = 1.5 * (dev.head<3>().squaredNorm() + 2 * dev(3) * dev(3));
  return mean + q2 / (p.M * p.M * std::max(mean + p.k * s, kMinimumPressure));
}

BarcelonaModuli barcelona_moduli(const BarcelonaParameters& p, const Stress4& sigma, double e) {
  const double K = (1 + e) * std::max(mean_pressure_of(sigma), kMinimumPressure) / p.kappa;
  return {K, p.G > 0 ? p.G : 1.5 * (1 - 2 * p.nu) / (1 + p.nu) * K};
}

BarcelonaUpdate barcelona_update(const BarcelonaParameters& p, const Stress4& sigma_n, const BarcelonaState& start,
                                 double s_n, double s, const Strain4& d_eps) {
  if (!(start.e > 0)) throw Error("modèle de Barcelone : l'indice des vides doit être positif");
  if (-(1 + start.e) * (d_eps(0) + d_eps(1) + d_eps(2)) > kLargestLogGrowth * p.kappa)
    throw Error("modèle de Barcelone : compression trop grande en un seul pas ; réduisez le pas");
  const double p_n = mean_pressure_of(sigma_n);
  Step st{p, start, sigma_n, p_n, std::max(p_n, kMinimumPressure), s_n, barcelona_flow_coefficient(p), false};
  const Input in = input_of(d_eps, s);
  Solution at;
  bool lc = false;
  const auto solve = [&] {
    at = {};
    const Trial trial = trial_at(st, in, 0, 0);
    lc = trial.f.v > kYieldTolerance * size_of(trial);
    if (!lc) return trial;
    at = return_to_surface(st, in, std::max({trial.p_0.v, std::sqrt(trial.q2.v), std::fabs(trial.p.v), kMinimumPressure}));
    return trial_at(st, in, at.x, at.L);
  };
  Trial t = solve();
  st.suction_governs = p.suction_increase && s > start.s_0 && t.X.v > at.x;
  if (st.suction_governs) t = solve();
  BarcelonaUpdate out;
  out.sigma = stress_of(t);
  const auto J = derivatives(t, at, lc);
  out.D = J.leftCols<kStrainComponents>();
  out.D_s = J.col(kSuction);
  out.state.p_0 = t.p_0_star.v;
  out.state.e = (1 + start.e) * std::exp(d_eps(0) + d_eps(1) + d_eps(2)) - 1;
  out.state.s_0 = start.s_0;
  if (p.suction_increase)
    out.state.s_0 = (start.s_0 + p.p_atm) * std::exp(t.v.v * t.e_p.v / (p.suction_increase->lambda_s - p.kappa_s)) - p.p_atm;
  out.status = st.suction_governs ? (lc ? BarcelonaStatus::Both : BarcelonaStatus::SuctionIncrease)
                                  : (lc ? BarcelonaStatus::LoadingCollapse : BarcelonaStatus::Elastic);
  return out;
}

}
