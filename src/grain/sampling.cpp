#include "grain/sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>

#include "grain/errors.h"
#include "grain/random.h"

namespace grain {

namespace {

void check(bool ok, const std::string& msg) { require(ok, "fiabilité : " + msg); }

double open_unit(Random& random) { return std::max(random.unit(), 0x1p-54); }

MatX monte_carlo(Eigen::Index draws, Eigen::Index parameters, Random& random) {
  MatX z(draws, parameters);
  for (Eigen::Index i = 0; i < draws; ++i)
    for (Eigen::Index j = 0; j < parameters; ++j) z(i, j) = normal_quantile(open_unit(random));
  return z;
}

std::vector<Eigen::Index> permutation(Eigen::Index n, Random& random) {
  std::vector<Eigen::Index> p(static_cast<std::size_t>(n));
  std::iota(p.begin(), p.end(), 0);
  for (std::size_t i = p.size(); i > 1; --i) std::swap(p[i - 1], p[random.below(i)]);
  return p;
}

MatX latin_hypercube(Eigen::Index draws, const MatX& L, Random& random) {
  const Eigen::Index n = L.rows();
  MatX strata(draws, n), scores(draws, n);
  for (Eigen::Index j = 0; j < n; ++j) {
    const std::vector<Eigen::Index> order = permutation(draws, random);
    for (Eigen::Index i = 0; i < draws; ++i) {
      strata(i, j) = normal_quantile((static_cast<double>(i) + open_unit(random)) / static_cast<double>(draws));
      scores(i, j) = normal_quantile(static_cast<double>(order[static_cast<std::size_t>(i)] + 1) /
                                     static_cast<double>(draws + 1));
    }
  }
  const Eigen::LLT<MatX> llt(scores.transpose() * scores / static_cast<double>(draws));
  check(llt.info() == Eigen::Success, "hypercube latin : plus de tirages que de paramètres attendus");
  const MatX target = llt.matrixL().solve(scores.transpose()).transpose() * L.transpose();
  MatX z(draws, n);
  std::vector<Eigen::Index> rank(static_cast<std::size_t>(draws));
  for (Eigen::Index j = 0; j < n; ++j) {
    std::iota(rank.begin(), rank.end(), 0);
    std::sort(rank.begin(), rank.end(), [&](Eigen::Index a, Eigen::Index b) {
      return target(a, j) != target(b, j) ? target(a, j) < target(b, j) : a < b;
    });
    for (Eigen::Index i = 0; i < draws; ++i) z(rank[static_cast<std::size_t>(i)], j) = strata(i, j);
  }
  return z;
}

}

MatX correlation_factor(const std::vector<Distribution>& laws, const std::vector<std::vector<double>>& correlation) {
  const auto n = static_cast<Eigen::Index>(laws.size());
  MatX R = MatX::Identity(n, n);
  if (correlation.empty()) return R;
  check(correlation.size() == laws.size(), "une ligne de corrélations par paramètre attendue");
  for (std::size_t i = 0; i < laws.size(); ++i) {
    check(correlation[i].size() == laws.size() && correlation[i][i] == 1,
          "matrice de corrélation carrée, de diagonale unité, attendue");
    for (std::size_t j = 0; j < i; ++j) {
      const double r = correlation[i][j];
      check(r == correlation[j][i] && std::fabs(r) < 1, "matrice de corrélation symétrique, de termes dans ]-1, 1[, attendue");
      const auto a = static_cast<Eigen::Index>(i), b = static_cast<Eigen::Index>(j);
      R(a, b) = R(b, a) = nataf_correlation(laws[i], laws[j], r);
    }
  }
  const Eigen::LLT<MatX> llt(R);
  check(llt.info() == Eigen::Success, "matrice de corrélation définie positive attendue");
  return llt.matrixL();
}

MatX normal_draws(Sampling sampling, int draws, const MatX& L, std::uint64_t seed) {
  Random random(seed);
  if (sampling == Sampling::LatinHypercube) return latin_hypercube(draws, L, random);
  return monte_carlo(draws, L.rows(), random) * L.transpose();
}

Moments moments(const std::vector<double>& values) {
  Moments m;
  double sum = 0, squares = 0;
  for (const double v : values)
    if (std::isfinite(v)) sum += v, ++m.count;
  if (m.count == 0) return m;
  m.mean = sum / m.count;
  for (const double v : values)
    if (std::isfinite(v)) squares += (v - m.mean) * (v - m.mean);
  m.standard_deviation = m.count > 1 ? std::sqrt(squares / (m.count - 1)) : 0;
  return m;
}

double reliability_index(double p) {
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  return p <= 0 ? kInfinity : p >= 1 ? -kInfinity : -normal_quantile(p);
}

FailureEstimate failure_estimate(int failures, int draws) {
  FailureEstimate e;
  e.probability = static_cast<double>(failures) / draws;
  e.coefficient_of_variation = failures > 0 ? std::sqrt((1 - e.probability) / (draws * e.probability))
                                            : std::numeric_limits<double>::infinity();
  e.beta = reliability_index(e.probability);
  return e;
}

}
