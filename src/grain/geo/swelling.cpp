#include "grain/geo/swelling.h"

#include <algorithm>
#include <cmath>
#include <optional>

#include "grain/core.h"

namespace grain::geo {
namespace {

constexpr int kMaxIterations = 60, kMaxHalvings = 12;
constexpr double kRoundOff = 1e-11;
constexpr double kSmallestPart = 1e-4;
constexpr double kRateErrorWeight = 4;
constexpr double kEqualValues = 1e-12;

struct Value {
  double f = 0, slope = 0;
};

struct TensorValue {
  Stress4 value;
  Tangent4 slope;
};

template <class Function>
TensorValue isotropic_function(const Stress4& t, const Function& f) {
  const double mean = (t(0) + t(1)) / 2, half = (t(0) - t(1)) / 2, radius = std::hypot(half, t(3));
  const double angle = std::atan2(t(3), half) / 2, c = std::cos(angle), s = std::sin(angle);
  const Value one = f(mean + radius), two = f(mean - radius), out = f(t(2));
  const bool equal = 2 * radius <= kEqualValues * (std::fabs(mean) + radius);
  const double turn = equal ? (one.slope + two.slope) / 2 : (one.f - two.f) / (2 * radius);
  const Stress4 first(c * c, s * s, 0, c * s), second(s * s, c * c, 0, -c * s), shear(-2 * c * s, 2 * c * s, 0, c * c - s * s);
  const Stress4 z(0, 0, 1, 0);
  const Stress4 along_first(c * c, s * s, 0, 2 * c * s), along_second(s * s, c * c, 0, -2 * c * s);
  const Stress4 across(-c * s, c * s, 0, c * c - s * s);
  return {one.f * first + two.f * second + out.f * z,
          one.slope * first * along_first.transpose() + two.slope * second * along_second.transpose() +
              turn * shear * across.transpose() + out.slope * z * z.transpose()};
}

Value positive_part(double x) { return x > 0 ? Value{x, 1} : Value{}; }

Stress4 tensor_of(const Strain4& e) { return {e(0), e(1), e(2), e(3) / 2}; }
Strain4 strain_of(const Stress4& t) { return {t(0), t(1), t(2), 2 * t(3)}; }
double volume(const Strain4& e) { return e(0) + e(1) + e(2); }

TensorValue final_strain(const Swelling& s, const Stress4& sigma) {
  return isotropic_function(sigma, [&s](double t) {
    const double p = -t;
    Value v{final_swelling(s, p), 0};
    if (p > s.sigma_min && p < s.sigma_q0) v.slope = s.k_q / (std::log(10.0) * p);
    return v;
  });
}

struct Growth {
  Stress4 held;
  double slope = 0;
};

Growth growth_over(const Swelling& s, const Stress4& sigma_n, const SwellingState& start, double x) {
  const double w = -std::expm1(-x), slope = 1 - w / x;
  const Stress4 first = final_strain(s, sigma_n).value;
  return {w * (first - tensor_of(start.strain)) - slope * first, slope};
}

class SwellingReturn {
 public:
  SwellingReturn(const Swelling& s, double E, double nu, const StrengthReturn& strength, const Stress4& trial, const Growth& growth)
      : s_(s), E_(E), nu_(nu), strength_(strength), D_(elastic_matrix(E, nu)), trial_(trial), growth_(growth),
        scale_(std::max(trial.lpNorm<Eigen::Infinity>(), s.sigma_q0)) {}

  struct Solution {
    StressUpdate update;
    Strain4 swelling;
  };

  Solution solve() const {
    Stress4 sigma = strength_(E_, nu_, trial_).sigma;
    double done = 0, part = 1;
    while (true) {
      const double next = std::min(1.0, done + part);
      const std::optional<Solution> found = newton(next, sigma);
      if (found && next == 1) return *found;
      if (found) {
        done = next, sigma = found->update.sigma, part *= 2;
      } else if ((part /= 4) < kSmallestPart) {
        fail("gonflement de la roche : la contrainte d'un point n'a pas convergé");
      }
    }
  }

 private:
  struct Trial {
    Stress4 sigma, residual;
    StressUpdate update;
    Strain4 swelling;
    Tangent4 P;
  };

  Trial at(double part, const Stress4& sigma) const {
    const TensorValue final = final_strain(s_, sigma);
    const TensorValue grown = isotropic_function(growth_.held + growth_.slope * final.value, positive_part);
    Trial t;
    t.sigma = sigma;
    t.swelling = part * strain_of(grown.value);
    t.P = part * growth_.slope * Stress4(1, 1, 1, 2).asDiagonal() * grown.slope * final.slope;
    t.update = strength_(E_, nu_, trial_ - D_ * t.swelling);
    t.residual = t.update.sigma - sigma;
    return t;
  }

  std::optional<Solution> newton(double part, const Stress4& from) const {
    const auto size = [](const Trial& t) { return t.residual.lpNorm<Eigen::Infinity>(); };
    Trial t = at(part, from);
    for (int i = 0; i < kMaxIterations; ++i) {
      const Tangent4 system = Tangent4::Identity() + t.update.D * t.P;
      if (size(t) <= kRoundOff * scale_) {
        StressUpdate u = t.update;
        u.D = system.partialPivLu().solve(t.update.D);
        return Solution{u, t.swelling};
      }
      const Stress4 step = system.partialPivLu().solve(t.residual);
      if (!step.allFinite()) return std::nullopt;
      Trial next = at(part, t.sigma + step);
      double length = 1;
      for (int h = 0; !(size(next) < size(t)); ++h) {
        if (h == kMaxHalvings) return std::nullopt;
        next = at(part, t.sigma + (length /= 2) * step);
      }
      t = next;
    }
    return std::nullopt;
  }

  const Swelling& s_;
  double E_, nu_;
  const StrengthReturn& strength_;
  Tangent4 D_;
  Stress4 trial_;
  Growth growth_;
  double scale_;
};

}

void validate_swelling(const Swelling& s) {
  require(std::isfinite(s.k_q) && s.k_q > 0, "le paramètre de gonflement k_q doit être strictement positif");
  require(std::isfinite(s.sigma_min) && s.sigma_min > 0, "la contrainte sous laquelle le gonflement plafonne doit être strictement positive");
  require(std::isfinite(s.sigma_q0) && s.sigma_q0 > s.sigma_min,
          "la pression maximale de gonflement doit dépasser la contrainte sous laquelle le gonflement plafonne");
  for (const double a : {s.A_0, s.A_el, s.A_pl})
    require(std::isfinite(a) && a >= 0, "les paramètres A_0, A_el et A_pl du gonflement doivent être positifs ou nuls");
  require(s.A_0 + s.A_el + s.A_pl > 0, "l'un des paramètres A_0, A_el et A_pl du gonflement doit être strictement positif");
}

double final_swelling(const Swelling& s, double p) {
  return p >= s.sigma_q0 ? 0 : s.k_q * std::log10(s.sigma_q0 / std::max(p, s.sigma_min));
}

double swelling_rate(const Swelling& s, const SwellingState& at) {
  return std::max(s.A_0 + s.A_el * at.elastic_volume + s.A_pl * at.plastic_volume, 0.0);
}

SwellingUpdate swelling_update(const Swelling& s, double E, double nu, const StrengthReturn& strength, const Stress4& sigma_n,
                               const SwellingState& start, const Strain4& d_eps, double dt) {
  const Stress4 trial = sigma_n + elastic_matrix(E, nu) * d_eps;
  const double x = swelling_rate(s, start) * dt;
  SwellingUpdate out{{}, start};
  Strain4 swelling = Strain4::Zero();
  if (x > 0) {
    const auto r = SwellingReturn(s, E, nu, strength, trial, growth_over(s, sigma_n, start, x)).solve();
    out.update = r.update;
    swelling = r.swelling;
  } else {
    out.update = strength(E, nu, trial);
  }
  const double elastic = (1 - 2 * nu) / E * volume(out.update.sigma - sigma_n);
  out.state.strain += swelling;
  out.state.elastic_volume += elastic;
  out.state.plastic_volume += volume(d_eps) - volume(swelling) - elastic;
  return out;
}

double swelling_step_error(const Swelling& s, const SwellingPoint& before, const SwellingPoint& after, const Tangent4& D, double dt) {
  const double start = swelling_rate(s, before.state) * dt, end = swelling_rate(s, after.state) * dt, mean = (start + end) / 2;
  if (!(mean > 0)) return 0;
  const Stress4 last = final_strain(s, after.sigma).value;
  const auto positive_strain = [](const Stress4& t) { return Strain4(strain_of(isotropic_function(t, positive_part).value)); };
  const auto grown = [&](double x) {
    const Growth g = growth_over(s, before.sigma, before.state, x);
    return positive_strain(g.held + g.slope * last);
  };
  const Strain4 taken = grown(mean), at_the_end = -std::expm1(-mean) * positive_strain(last - tensor_of(before.state.strain));
  const auto size = [&D](const Strain4& e) { return (D * e).lpNorm<Eigen::Infinity>(); };
  return size(at_the_end - taken) + kRateErrorWeight * size(taken - (after.state.strain - before.state.strain));
}

}
