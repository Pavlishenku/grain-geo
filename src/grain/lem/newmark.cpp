#include "grain/lem/newmark.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"
#include "grain/errors.h"
#include "grain/lem/analysis.h"

namespace grain::lem {

namespace {

constexpr double kFirstStep = 0.05, kStepGrowth = 2, kLargestAcceleration = 10;

double stop_time(double v0, double n0, double s, double h) {
  const double disc = n0 * n0 - 2 * s * v0;
  if (disc < 0) return h;
  const double q = -(n0 + std::copysign(std::sqrt(disc), n0)) / 2;
  double out = h;
  for (const double t : {s != 0 ? 2 * q / s : -1.0, q != 0 ? v0 / q : -1.0})
    if (t > 0 && t < out) out = t;
  return out;
}

}

double critical_acceleration(const SlopeModel& model, const SlipSurface& surface, const AnalysisOptions& options) {
  check_options(options);
  PreparedSlope slope(model);
  int iterations = 0;
  const auto excess = [&](double k_h) {
    ++iterations;
    slope.model.k_h = k_h;
    return analyse_prepared(slope, surface, options).factor - 1;
  };
  double a = 0, fa = excess(a), b = a, fb = fa;
  for (double step = fa > 0 ? kFirstStep : -kFirstStep; fa * fb > 0; step *= kStepGrowth) {
    a = b, fa = fb;
    b = a + step;
    require_converged(std::fabs(b) <= kLargestAcceleration,
                      "équilibre limite : aucune accélération ne ramène le coefficient de sécurité à 1", iterations);
    fb = excess(b);
  }
  while (fa != 0 && fb != 0 && std::fabs(fb) > options.tolerance) {
    require_converged(iterations < options.max_iterations, "équilibre limite : l'accélération critique ne converge pas",
                      iterations);
    const double c = a + (b - a) * fa / (fa - fb), fc = excess(c);
    if (fc * fb < 0) a = b, fa = fb;
    else fa /= 2;
    b = c, fb = fc;
  }
  return fa == 0 ? a : b;
}

SlidingHistory newmark_displacement(const Accelerogram& record, double k_c, double g) {
  const auto check = [](bool ok, const char* msg) { require(ok, std::string("déplacement de Newmark : ") + msg); };
  check(record.t.size() == record.a.size() && record.t.size() >= 2, "autant d'instants que d'accélérations, au moins deux");
  for (std::size_t i = 0; i < record.t.size(); ++i)
    check(std::isfinite(record.t[i]) && std::isfinite(record.a[i]) && (i == 0 || record.t[i] >= record.t[i - 1]),
          "instants non décroissants et accélérations finies attendus");
  check(std::isfinite(k_c) && k_c >= 0, "accélération critique positive attendue");
  check(g > 0, "accélération de la pesanteur positive attendue");
  SlidingHistory out;
  double v = 0, d = 0;
  out.displacement_history.push_back(0);
  for (std::size_t i = 0; i + 1 < record.t.size(); ++i) {
    double left = record.t[i + 1] - record.t[i];
    double n = record.a[i] - k_c * g;
    const double slope = left > 0 ? (record.a[i + 1] - record.a[i]) / left : 0;
    while (left > 0) {
      if (v <= 0 && (n < 0 || (n == 0 && slope <= 0))) {
        const double wait = slope > 0 ? -n / slope : left;
        if (wait >= left) break;
        left -= wait;
        n = 0;
      }
      const double t = v > 0 ? stop_time(v, n, slope, left) : (slope < 0 ? std::min(left, -2 * n / slope) : left);
      const double top = slope < 0 && n > 0 ? std::min(t, -n / slope) : (n > 0 || slope > 0 ? t : 0);
      out.velocity = std::max({out.velocity, v, v + n * top + slope * top * top / 2});
      d += t * (v + t * (n / 2 + t * slope / 6));
      v = t < left ? 0 : std::max(0.0, v + t * (n + t * slope / 2));
      n += slope * t;
      left -= t;
    }
    out.displacement_history.push_back(d);
  }
  out.displacement = d;
  return out;
}

}
