#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"
#include "grain/geo/dynamic_control.h"

namespace grain::geo {

namespace {

constexpr double kSampleRounding = 1e-12;
constexpr double kTwoPi = 2 * kPi;

void require_signal(bool ok, const std::string& message) {
  if (!ok) throw Error("signal dynamique : " + message);
}

void validate(const DynamicSignal& s) {
  require_signal(std::isfinite(s.amplitude), "amplitude non finie");
  if (s.kind == DynamicSignal::Kind::Harmonic) {
    require_signal(s.frequency > 0 && std::isfinite(s.frequency), "fréquence <= 0");
    require_signal(std::isfinite(s.phase), "phase non finie");
    return;
  }
  require_signal(s.times.size() >= 2 && s.times.size() == s.values.size(),
                 "un tableau a au moins deux instants et une valeur par instant");
  require_signal(s.times.front() == 0, "le premier instant d'un tableau est 0");
  for (std::size_t i = 0; i < s.times.size(); ++i) {
    require_signal(std::isfinite(s.times[i]) && std::isfinite(s.values[i]), "instant ou valeur non fini");
    require_signal(i == 0 || s.times[i] > s.times[i - 1], "instants non strictement croissants");
  }
}

std::vector<double> spline_curvatures(const std::vector<double>& t, const std::vector<double>& y) {
  const std::size_t n = t.size();
  std::vector<double> m(n, 0.0), c(n, 0.0), d(n, 0.0);
  for (std::size_t i = 1; i + 1 < n; ++i) {
    const double h0 = t[i] - t[i - 1], h1 = t[i + 1] - t[i];
    const double rhs = 6 * ((y[i + 1] - y[i]) / h1 - (y[i] - y[i - 1]) / h0);
    const double pivot = 2 * (h0 + h1) - h0 * c[i - 1];
    c[i] = h1 / pivot;
    d[i] = (rhs - h0 * d[i - 1]) / pivot;
  }
  for (std::size_t i = n - 1; i-- > 1;) m[i] = d[i] - c[i] * m[i + 1];
  return m;
}

}

RayleighDamping rayleigh_damping(double xi_1, double f_1, double xi_2, double f_2) {
  if (!(f_1 > 0) || !(f_2 > f_1) || !std::isfinite(f_2)) throw Error("amortissement de Rayleigh : 0 < f1 < f2 attendu");
  if (!(xi_1 >= 0) || !(xi_2 >= 0) || !std::isfinite(xi_1 + xi_2)) throw Error("amortissement de Rayleigh : taux négatif ou non fini");
  const double w1 = kTwoPi * f_1, w2 = kTwoPi * f_2, d = w2 * w2 - w1 * w1;
  const RayleighDamping r{2 * w1 * w2 * (xi_1 * w2 - xi_2 * w1) / d, 2 * (xi_2 * w2 - xi_1 * w1) / d};
  if (r.alpha < 0 || r.beta < 0)
    throw Error("amortissement de Rayleigh : taux trop différents pour ces fréquences (coefficient négatif)");
  return r;
}

double signal_value(const DynamicSignal& s, double t) {
  validate(s);
  if (s.kind == DynamicSignal::Kind::Harmonic) return s.amplitude * std::sin(kTwoPi * s.frequency * t + s.phase);
  if (t <= 0) return s.amplitude * s.values.front();
  if (t >= s.times.back()) return s.amplitude * s.values.back();
  const auto i = static_cast<std::size_t>(std::upper_bound(s.times.begin(), s.times.end(), t) - s.times.begin());
  const double r = (t - s.times[i - 1]) / (s.times[i] - s.times[i - 1]);
  return s.amplitude * (s.values[i - 1] + r * (s.values[i] - s.values[i - 1]));
}

MotionHistory::MotionHistory(const ImposedMotion& motion) : quantity_(motion.quantity) {
  using Quantity = ImposedMotion::Quantity;
  const DynamicSignal& s = motion.signal;
  validate(s);
  if (s.kind == DynamicSignal::Kind::Harmonic) {
    amplitude_ = s.amplitude, omega_ = kTwoPi * s.frequency, phase_ = s.phase;
    return;
  }
  const std::size_t n = s.times.size();
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) y[i] = s.amplitude * s.values[i];
  const std::vector<double> m = quantity_ == Quantity::Acceleration ? std::vector<double>(n, 0.0) : spline_curvatures(s.times, y);
  double u = 0, v = 0;
  for (std::size_t i = 0; i + 1 < n; ++i) {
    const double h = s.times[i + 1] - s.times[i];
    const double slope = (y[i + 1] - y[i]) / h - h * (2 * m[i] + m[i + 1]) / 6;
    const double q[4] = {y[i], slope, m[i] / 2, (m[i + 1] - m[i]) / (6 * h)};
    Piece p;
    p.t = s.times[i];
    if (quantity_ == Quantity::Displacement) {
      p.c[0] = q[0] - y[0], p.c[1] = q[1], p.c[2] = q[2], p.c[3] = q[3];
    } else if (quantity_ == Quantity::Velocity) {
      p.c[0] = u, p.c[1] = q[0], p.c[2] = q[1] / 2, p.c[3] = q[2] / 3, p.c[4] = q[3] / 4;
    } else {
      p.c[0] = u, p.c[1] = v, p.c[2] = q[0] / 2, p.c[3] = q[1] / 6;
    }
    pieces_.push_back(p);
    const Motion end = at(s.times[i + 1]);
    u = end.u, v = end.v;
  }
  Piece rest;
  rest.t = s.times.back();
  rest.c[0] = u, rest.c[1] = quantity_ == Quantity::Acceleration ? v : 0;
  pieces_.push_back(rest);
}

Motion MotionHistory::at(double t) const {
  using Quantity = ImposedMotion::Quantity;
  if (pieces_.empty()) {
    const double A = amplitude_, w = omega_, s = std::sin(w * t + phase_), c = std::cos(w * t + phase_);
    const double s0 = std::sin(phase_), c0 = std::cos(phase_);
    if (quantity_ == Quantity::Displacement) return {A * (s - s0), A * w * c, -A * w * w * s};
    if (quantity_ == Quantity::Velocity) return {A * (c0 - c) / w, A * s, A * w * c};
    return {A * (c0 * t / w + (s0 - s) / (w * w)), A * (c0 - c) / w, A * s};
  }
  const double before = t * (1 - kSampleRounding);
  auto it = std::lower_bound(pieces_.begin(), pieces_.end(), before, [](const Piece& p, double v) { return p.t < v; });
  if (it != pieces_.begin()) --it;
  const double* c = it->c;
  const double s = t - it->t;
  return {c[0] + s * (c[1] + s * (c[2] + s * (c[3] + s * c[4]))), c[1] + s * (2 * c[2] + s * (3 * c[3] + s * 4 * c[4])),
          2 * c[2] + s * (6 * c[3] + s * 12 * c[4])};
}

}
