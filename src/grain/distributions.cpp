#include "grain/distributions.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/core.h"
#include "grain/errors.h"
#include "grain/geo/triangle_element.h"

namespace grain {

namespace {

using Law = Distribution::Law;

struct Lognormal {
  double location = 0, scale = 0;
};
Lognormal lognormal(const Distribution& d) {
  const double v = d.standard_deviation / d.mean, s2 = std::log1p(v * v);
  return {std::log(d.mean) - s2 / 2, std::sqrt(s2)};
}

struct Shapes {
  double a = 1, b = 1;
};
Shapes shapes(const Distribution& d) {
  const double range = d.maximum - d.minimum, m = (d.mean - d.minimum) / range;
  const double k = m * (1 - m) / std::pow(d.standard_deviation / range, 2) - 1;
  return {k * m, k * (1 - m)};
}

double incomplete_beta(double a, double b, double x) {
  constexpr double kTiny = 1e-300, kPrecision = 1e-15;
  constexpr int kTerms = 10000;
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  if (x > (a + 1) / (a + b + 2)) return 1 - incomplete_beta(b, a, 1 - x);
  const auto kept = [](double v) { return std::fabs(v) < kTiny ? kTiny : v; };
  double c = 1, d = 1 / kept(1 - (a + b) * x / (a + 1)), h = d;
  for (int m = 1; m <= kTerms; ++m) {
    const double even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
    d = 1 / kept(1 + even * d), c = kept(1 + even / c), h *= d * c;
    const double odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1));
    d = 1 / kept(1 + odd * d), c = kept(1 + odd / c);
    h *= d * c;
    if (std::fabs(d * c - 1) < kPrecision) break;
  }
  const double front = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x);
  return std::exp(front) * h / a;
}

double beta_quantile(const Shapes& s, double p) {
  double low = 0, high = 1;
  for (int i = 0; i < std::numeric_limits<double>::digits; ++i) {
    const double middle = (low + high) / 2;
    (incomplete_beta(s.a, s.b, middle) < p ? low : high) = middle;
  }
  return (low + high) / 2;
}

double standard_deviation(const Distribution& d) {
  return d.law == Law::Uniform ? (d.maximum - d.minimum) / std::sqrt(12.0) : d.standard_deviation;
}
double mean(const Distribution& d) { return d.law == Law::Uniform ? (d.minimum + d.maximum) / 2 : d.mean; }

double physical_correlation(const Distribution& a, const Distribution& b, double r) {
  constexpr double kSpan = 8;
  constexpr int kPanels = 16, kPoints = 5;
  static const geo::GaussRule rule = geo::gauss_legendre(kPoints);
  std::vector<double> z, w, xa, xb;
  for (int k = 0; k < kPanels; ++k)
    for (int i = 0; i < kPoints; ++i) {
      const double half = kSpan / kPanels;
      const double s = -kSpan + half * (2 * k + 1 + rule.abscissa[static_cast<std::size_t>(i)]);
      z.push_back(s);
      w.push_back(half * rule.weight[static_cast<std::size_t>(i)] * std::exp(-s * s / 2) / std::sqrt(2 * kPi));
    }
  const double root = std::sqrt(1 - r * r);
  double sum = 0;
  for (std::size_t i = 0; i < z.size(); ++i) {
    double inner = 0;
    for (std::size_t j = 0; j < z.size(); ++j) inner += w[j] * from_normal(b, r * z[i] + root * z[j]);
    sum += w[i] * (from_normal(a, z[i]) - mean(a)) * inner;
  }
  return sum / (standard_deviation(a) * standard_deviation(b));
}

}

void validate_distribution(const Distribution& d, const std::string& who) {
  for (const double v : {d.mean, d.standard_deviation, d.minimum, d.maximum})
    require(std::isfinite(v), who + " : paramètres de la loi finis attendus");
  if (d.law != Law::Uniform) require(d.standard_deviation > 0, who + " : écart type positif attendu");
  if (d.law == Law::Lognormal) require(d.mean > 0, who + " : moyenne d'une loi lognormale positive attendue");
  if (d.law == Law::Uniform || d.law == Law::Beta) require(d.maximum > d.minimum, who + " : minimum < maximum attendu");
  if (d.law == Law::Beta) {
    require(d.mean > d.minimum && d.mean < d.maximum, who + " : moyenne d'une loi bêta entre ses bornes attendue");
    require(shapes(d).a > 0, who + " : écart type trop grand pour les bornes de la loi bêta");
  }
}

double normal_cdf(double z) { return std::erfc(-z / std::sqrt(2.0)) / 2; }

double normal_quantile(double p) {
  require(p > 0 && p < 1, "quantile normal : probabilité dans ]0, 1[ attendue");
  const double q = std::min(p, 1 - p), t = std::sqrt(-2 * std::log(q));
  double z = -(t - (2.515517 + t * (0.802853 + t * 0.010328)) / (1 + t * (1.432788 + t * (0.189269 + t * 0.001308))));
  constexpr int kNewton = 4;
  for (int i = 0; i < kNewton; ++i) z -= (normal_cdf(z) - q) * std::sqrt(2 * kPi) * std::exp(z * z / 2);
  return p <= 0.5 ? z : -z;
}

double from_normal(const Distribution& d, double z) {
  switch (d.law) {
    case Law::Normal: return d.mean + d.standard_deviation * z;
    case Law::Lognormal: {
      const Lognormal l = lognormal(d);
      return std::exp(l.location + l.scale * z);
    }
    case Law::Uniform: return d.minimum + (d.maximum - d.minimum) * normal_cdf(z);
    case Law::Beta: break;
  }
  return d.minimum + (d.maximum - d.minimum) * beta_quantile(shapes(d), normal_cdf(z));
}

double quantile(const Distribution& d, double p) { return from_normal(d, normal_quantile(p)); }

double nataf_correlation(const Distribution& a, const Distribution& b, double correlation) {
  if (correlation == 0 || (a.law == Law::Normal && b.law == Law::Normal)) return correlation;
  constexpr double kLargest = 1 - 1e-9, kTolerance = 1e-8;
  double low = -kLargest, high = kLargest;
  require(physical_correlation(a, b, low) <= correlation && physical_correlation(a, b, high) >= correlation,
          "fiabilité : corrélation impossible entre ces deux lois");
  while (high - low > kTolerance) {
    const double middle = (low + high) / 2;
    (physical_correlation(a, b, middle) < correlation ? low : high) = middle;
  }
  return (low + high) / 2;
}

}
