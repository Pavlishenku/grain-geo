#include "grain/geo/rock_creep.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>

#include "grain/core.h"
#include "grain/geo/water_properties.h"

namespace grain::geo {
namespace {

constexpr double kGasConstant = 8.314462618;
const double kStage = 1 - 1 / std::sqrt(2.0);
constexpr int kMaxIterations = 200;
constexpr double kRoundOff = 1e-14;
constexpr double kStepSafety = 0.9, kLeastStepChange = 0.1;

Stress4 deviator(const Stress4& sigma) {
  const double mean = (sigma(0) + sigma(1) + sigma(2)) / 3;
  return sigma - mean * Stress4(1, 1, 1, 0);
}

double deviatoric_stress(const Stress4& s) {
  return std::sqrt(1.5 * (s(0) * s(0) + s(1) * s(1) + s(2) * s(2) + 2 * s(3) * s(3)));
}

Stress4 deviatoric_gradient(const Stress4& s, double q) {
  if (!(q > 0)) return Stress4::Zero();
  return 1.5 / q * Stress4(s(0), s(1), s(2), 2 * s(3));
}

class Relaxation {
 public:
  Relaxation(const RockCreep& c, double E, double nu, const StrengthReturn& strength, const Stress4& trial, double dt,
             double celsius)
      : c_(c), strength_(strength), G_(E / (2 * (1 + nu))), K_(E / (3 * (1 - 2 * nu))), s_trial_(deviator(trial)),
        mean_(trial - s_trial_), q_trial_(deviatoric_stress(s_trial_)), dt_(dt), celsius_(celsius) {}

  CreepUpdate solve() const {
    Trial t = at(0);
    if (t.phi == 0) return {t.update, 0};
    t = at(elastic_eta());
    if (t.update.status != PlasticStatus::Elastic) t = with_strength(t);
    StressUpdate& u = t.update;
    if (t.slope != 0) u.D -= t.slope / (1 + t.slope * t.g.dot(t.a)) * t.a * (t.g.transpose() * u.D);
    return {u, t.eta * t.q / (3 * G_)};
  }

 private:
  struct Trial {
    double eta = 0, q = 0, phi = 0, slope = 0;
    StressUpdate update;
    Stress4 a, g;
    double residual() const { return eta - phi; }
    double derivative() const { return 1 + slope * g.dot(a); }
  };

  Trial at(double eta) const {
    Trial t;
    t.eta = eta;
    const double G = G_ / (1 + eta);
    t.update = strength_(9 * K_ * G / (3 * K_ + G), (3 * K_ - 2 * G) / (2 * (3 * K_ + G)), mean_ + s_trial_ / (1 + eta));
    const Stress4 s = deviator(t.update.sigma);
    t.q = deviatoric_stress(s);
    t.g = deviatoric_gradient(s, t.q);
    t.a = t.update.D * Strain4(s(0), s(1), s(2), 2 * s(3)) / (2 * G_);
    if (t.q > 0) {
      const CreepRate e = creep_rate(c_, t.q, celsius_);
      t.phi = 3 * G_ * dt_ * e.value / t.q;
      t.slope = (3 * G_ * dt_ * e.slope - t.phi) / t.q;
    }
    return t;
  }

  double elastic_eta() const {
    double q = q_trial_;
    for (int i = 0; i < kMaxIterations; ++i) {
      const CreepRate e = creep_rate(c_, q, celsius_);
      const double step = (q + 3 * G_ * dt_ * e.value - q_trial_) / (1 + 3 * G_ * dt_ * e.slope);
      q -= step;
      if (std::fabs(step) <= kRoundOff * q_trial_) return q_trial_ / q - 1;
    }
    fail("fluage de la roche : la relaxation d'un point n'a pas convergé");
  }

  Trial with_strength(Trial t) const {
    double low = 0, high = std::numeric_limits<double>::infinity();
    for (int i = 0; i < kMaxIterations; ++i) {
      const double h = t.residual();
      (h > 0 ? high : low) = t.eta;
      double next = t.eta - h / t.derivative();
      if (!(next > low && next < high) && next != t.eta) next = std::isfinite(high) ? (low + high) / 2 : 2 * t.eta + 1;
      const double step = next - t.eta;
      t = at(next);
      if (std::fabs(step) <= kRoundOff * (1 + next)) return t;
    }
    fail("fluage de la roche : la contrainte d'un point à la rupture n'a pas convergé");
  }

  const RockCreep& c_;
  const StrengthReturn& strength_;
  double G_, K_;
  Stress4 s_trial_, mean_;
  double q_trial_, dt_, celsius_;
};

}

void validate_rock_creep(const RockCreep& c) {
  require(std::isfinite(c.temperature) && c.temperature > kAbsoluteZero, "la température du fluage doit dépasser -273,15 °C");
  const auto validate = [](const CreepMechanism& m) {
    require(std::isfinite(m.A) && m.A > 0, "la vitesse de référence A du fluage doit être strictement positive");
    require(std::isfinite(m.n) && m.n >= 1, "l'exposant n du fluage doit être au moins égal à 1");
    require(std::isfinite(m.sigma_ref) && m.sigma_ref > 0, "la contrainte de référence du fluage doit être strictement positive");
    require(std::isfinite(m.Q) && m.Q >= 0, "l'énergie d'activation Q du fluage doit être positive ou nulle");
    require(std::isfinite(m.threshold) && m.threshold >= 0, "la contrainte seuil du fluage doit être positive ou nulle");
  };
  validate(c.first);
  if (c.second) validate(*c.second);
}

CreepRate creep_rate(const RockCreep& c, double q, double celsius) {
  CreepRate out;
  const auto add = [&](const CreepMechanism& m) {
    const double x = (q - m.threshold) / m.sigma_ref;
    if (!(x > 0)) return;
    const double A = m.A * std::exp(-m.Q / (kGasConstant * (celsius - kAbsoluteZero)));
    out.value += A * std::pow(x, m.n);
    out.slope += A * m.n / m.sigma_ref * std::pow(x, m.n - 1);
  };
  add(c.first);
  if (c.second) add(*c.second);
  return out;
}

CreepUpdate rock_creep_update(const RockCreep& c, double E, double nu, const StrengthReturn& strength, const Stress4& sigma_n,
                              const Strain4& d_eps, double dt, const StepTemperature& celsius) {
  const Tangent4 elastic = elastic_matrix(E, nu);
  if (!(dt > 0)) return {strength(E, nu, sigma_n + elastic * d_eps), 0};
  const Stress4 part = kStage * elastic * d_eps;
  const auto stage = [&](const Stress4& from, double T) {
    return Relaxation(c, E, nu, strength, from + part, kStage * dt, T).solve();
  };
  const CreepUpdate first = stage(sigma_n, celsius.start + kStage * (celsius.end - celsius.start));
  CreepUpdate out = stage(sigma_n + (1 - kStage) / kStage * (first.update.sigma - sigma_n), celsius.end);
  out.update.D = out.update.D * ((1 - kStage) * elastic.inverse() * first.update.D + kStage * Tangent4::Identity());
  out.strain += (1 - kStage) / kStage * first.strain;
  return out;
}

double creep_step_error(const RockCreep& c, double G, const CreepStep& step, double dt) {
  const CreepRate before = creep_rate(c, step.q0, step.celsius.start), after = creep_rate(c, step.q1, step.celsius.end);
  return 1.5 * G * dt * std::fabs(after.value - before.value) / (1 + 3 * G * dt * after.slope);
}

double creep_step_length(double error_ratio) {
  if (!(error_ratio > 0)) return std::numeric_limits<double>::infinity();
  return std::max(kStepSafety / std::sqrt(error_ratio), kLeastStepChange);
}

}
