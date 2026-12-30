#include "grain/least_squares.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"
#include "grain/random.h"

namespace grain {

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;

constexpr double kFirstDamping = 1e-3;
constexpr double kLargestDamping = 1e16;
constexpr double kRankTolerance = 1e-12;
constexpr int kMembersPerParameter = 10, kFewestMembers = 4;

struct Problem {
  const Residuals& residuals;
  std::vector<BoundedParameter> p;
  int evaluations = 0;

  std::optional<VectorXd> at(const VectorXd& x) {
    ++evaluations;
    auto r = residuals(x);
    if (r && !r->allFinite()) r.reset();
    return r;
  }
  VectorXd clamp(VectorXd x) const {
    for (Eigen::Index i = 0; i < x.size(); ++i) x[i] = std::clamp(x[i], bound(i).lower, bound(i).upper);
    return x;
  }
  const BoundedParameter& bound(Eigen::Index i) const { return p[static_cast<std::size_t>(i)]; }
};

void validate(const std::vector<BoundedParameter>& p, const LeastSquaresOptions& o) {
  if (p.empty()) throw Error("moindres carrés : aucun paramètre");
  for (std::size_t i = 0; i < p.size(); ++i) {
    const std::string who = "moindres carrés : paramètre " + std::to_string(i + 1);
    if (!(p[i].lower < p[i].upper)) throw Error(who + " : borne inférieure au moins égale à la borne supérieure");
    if (!std::isfinite(p[i].start) || p[i].start < p[i].lower || p[i].start > p[i].upper)
      throw Error(who + " : valeur de départ hors de ses bornes");
    if (o.global && !(std::isfinite(p[i].lower) && std::isfinite(p[i].upper)))
      throw Error(who + " : la recherche globale demande des bornes finies");
  }
  if (o.iterations < 1) throw Error("moindres carrés : nombre d'itérations inférieur à 1");
  if (!(o.tolerance > 0 && o.tolerance < 1)) throw Error("moindres carrés : tolérance hors de ]0, 1[");
  if (!(o.difference > 0 && o.difference < 1)) throw Error("moindres carrés : pas des différences finies hors de ]0, 1[");
  if (!o.global) return;
  if (o.global->population != 0 && o.global->population < kFewestMembers)
    throw Error("moindres carrés : population inférieure à " + std::to_string(kFewestMembers));
  if (o.global->generations < 1) throw Error("moindres carrés : nombre de générations inférieur à 1");
  if (!(o.global->weight > 0 && o.global->weight <= 2)) throw Error("moindres carrés : poids des différences hors de ]0, 2]");
  if (!(o.global->crossover >= 0 && o.global->crossover <= 1)) throw Error("moindres carrés : taux de croisement hors de [0, 1]");
}

double magnitude(double x, const BoundedParameter& b) {
  if (x != 0) return std::fabs(x);
  const double width = b.upper - b.lower;
  return std::isfinite(width) ? width : 1;
}

MatrixXd jacobian(Problem& problem, const VectorXd& x, const VectorXd& r, double difference) {
  MatrixXd J = MatrixXd::Zero(r.size(), x.size());
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const double h = difference * magnitude(x[i], problem.bound(i));
    VectorXd ends[2] = {r, r};
    double at[2] = {0, 0};
    for (const int side : {0, 1}) {
      VectorXd y = x;
      y[i] += side == 0 ? -h : h;
      if (y[i] < problem.bound(i).lower || y[i] > problem.bound(i).upper) continue;
      if (auto s = problem.at(y); s && s->size() == r.size()) ends[side] = std::move(*s), at[side] = y[i] - x[i];
    }
    if (at[1] > at[0]) J.col(i) = (ends[1] - ends[0]) / (at[1] - at[0]);
  }
  return J;
}

int side(double x, const BoundedParameter& b) { return x <= b.lower ? -1 : x >= b.upper ? 1 : 0; }

MatrixXd columns(const MatrixXd& J, const std::vector<Eigen::Index>& keep) {
  MatrixXd out(J.rows(), static_cast<Eigen::Index>(keep.size()));
  for (std::size_t k = 0; k < keep.size(); ++k) out.col(static_cast<Eigen::Index>(k)) = J.col(keep[k]);
  return out;
}

struct Search {
  Problem& problem;
  const LeastSquaresOptions& options;
  VectorXd x, r;
  double cost = 0;
  bool stopped = false;

  bool report(double share) {
    if (options.progress && !options.progress(share, cost)) stopped = true;
    return !stopped;
  }
  void evolve(const GlobalSearch& g);
  void descend(LeastSquaresFit& fit);
};

void Search::evolve(const GlobalSearch& g) {
  const Eigen::Index n = x.size();
  const auto members = static_cast<std::size_t>(g.population > 0 ? g.population : std::max<int>(kFewestMembers, kMembersPerParameter * static_cast<int>(n)));
  Random random(g.seed);
  const auto cost_of = [&](const VectorXd& y) {
    const auto s = problem.at(y);
    return s ? s->squaredNorm() : std::numeric_limits<double>::infinity();
  };
  std::vector<VectorXd> member(members, x);
  std::vector<double> costs(members, cost);
  for (std::size_t k = 1; k < members; ++k) {
    for (Eigen::Index i = 0; i < n; ++i)
      member[k][i] = problem.bound(i).lower + random.unit() * (problem.bound(i).upper - problem.bound(i).lower);
    costs[k] = cost_of(member[k]);
  }
  for (int generation = 0; generation < g.generations && !stopped; ++generation) {
    for (std::size_t k = 0; k < members; ++k) {
      std::size_t a = 0, b = 0, c = 0;
      do a = random.below(members); while (a == k);
      do b = random.below(members); while (b == k || b == a);
      do c = random.below(members); while (c == k || c == a || c == b);
      const auto always = static_cast<Eigen::Index>(random.below(static_cast<std::size_t>(n)));
      VectorXd y = member[k];
      for (Eigen::Index i = 0; i < n; ++i) {
        const bool crossed = random.unit() < g.crossover;
        if (crossed || i == always) y[i] = member[a][i] + g.weight * (member[b][i] - member[c][i]);
      }
      y = problem.clamp(y);
      const double trial = cost_of(y);
      if (trial <= costs[k]) member[k] = y, costs[k] = trial;
    }
    const auto best = static_cast<std::size_t>(std::min_element(costs.begin(), costs.end()) - costs.begin());
    x = member[best], cost = costs[best];
    report(static_cast<double>(generation + 1) / g.generations);
  }
  r = *problem.at(x);
}

void Search::descend(LeastSquaresFit& fit) {
  const Eigen::Index n = x.size();
  VectorXd D = VectorXd::Zero(n);
  double mu = kFirstDamping, growth = 2;
  while (fit.iterations < options.iterations && !stopped) {
    ++fit.iterations;
    const MatrixXd J = jacobian(problem, x, r, options.difference);
    const VectorXd g = J.transpose() * r;
    D = D.cwiseMax(J.colwise().squaredNorm().transpose());
    std::vector<Eigen::Index> free;
    for (Eigen::Index i = 0; i < n; ++i)
      if (D[i] > 0 && side(x[i], problem.bound(i)) * g[i] >= 0) free.push_back(i);
    const auto m = static_cast<Eigen::Index>(free.size());
    if (m == 0 || cost == 0) {
      fit.converged = true;
      return;
    }
    const MatrixXd Jf = columns(J, free);
    const MatrixXd A = Jf.transpose() * Jf;
    VectorXd gf(m), Df(m);
    for (Eigen::Index k = 0; k < m; ++k) gf[k] = g[free[static_cast<std::size_t>(k)]], Df[k] = D[free[static_cast<std::size_t>(k)]];
    for (;;) {
      const VectorXd step = (A + MatrixXd((mu * Df).asDiagonal())).ldlt().solve(-gf);
      VectorXd y = x;
      for (Eigen::Index k = 0; k < m; ++k) y[free[static_cast<std::size_t>(k)]] += step[k];
      y = problem.clamp(y);
      VectorXd taken(m);
      for (Eigen::Index k = 0; k < m; ++k) taken[k] = y[free[static_cast<std::size_t>(k)]] - x[free[static_cast<std::size_t>(k)]];
      const double predicted = -(2 * gf.dot(taken) + taken.dot(A * taken));
      double relative = 0;
      for (Eigen::Index i = 0; i < n; ++i) relative = std::max(relative, std::fabs(y[i] - x[i]) / magnitude(x[i], problem.bound(i)));
      if (std::fabs(predicted) <= options.tolerance * cost || relative <= options.tolerance) {
        fit.converged = true;
      }
      const auto s = relative > 0 ? problem.at(y) : std::nullopt;
      const double trial = s && s->size() == r.size() ? s->squaredNorm() : std::numeric_limits<double>::infinity();
      if (trial < cost) {
        const double gain = predicted > 0 ? (cost - trial) / predicted : 1;
        if (cost - trial <= options.tolerance * cost && gain > 0.25) fit.converged = true;
        x = y, r = *s, cost = trial;
        mu *= std::max(1.0 / 3, 1 - std::pow(2 * gain - 1, 3));
        growth = 2;
        break;
      }
      if (fit.converged) return;
      mu *= growth, growth *= 2;
      if (mu > kLargestDamping) {
        fit.message = "aucun pas ne diminue plus l'écart";
        return;
      }
    }
    report(static_cast<double>(fit.iterations) / options.iterations);
    if (fit.converged) return;
  }
  fit.message = stopped ? "calage interrompu" : "nombre d'itérations atteint sans convergence";
}

void estimate(Problem& problem, double difference, LeastSquaresFit& fit) {
  const Eigen::Index n = fit.x.size(), N = fit.residuals.size();
  fit.at_bound.assign(static_cast<std::size_t>(n), 0);
  fit.deviation = VectorXd::Zero(n);
  fit.covariance = fit.correlation = MatrixXd::Zero(n, n);
  std::vector<Eigen::Index> free;
  for (Eigen::Index i = 0; i < n; ++i) {
    fit.at_bound[static_cast<std::size_t>(i)] = side(fit.x[i], problem.bound(i));
    if (fit.at_bound[static_cast<std::size_t>(i)] == 0) free.push_back(i);
  }
  const auto m = static_cast<Eigen::Index>(free.size());
  const auto unknown = [&](const char* why) {
    if (fit.converged) fit.message = why;
  };
  if (m == 0) return;
  if (N <= m) return unknown("pas plus de mesures que de paramètres libres : précision inconnue");
  const MatrixXd J = columns(jacobian(problem, fit.x, fit.residuals, difference), free);
  const VectorXd norm = J.colwise().norm();
  if (!(norm.minCoeff() > 0)) return unknown("un paramètre n'agit pas sur les mesures : précision inconnue");
  const MatrixXd unit = J * norm.cwiseInverse().asDiagonal();
  const Eigen::SelfAdjointEigenSolver<MatrixXd> modes(unit.transpose() * unit);
  if (modes.eigenvalues().minCoeff() <= kRankTolerance) return unknown("les mesures ne séparent pas les paramètres : précision inconnue");
  fit.identifiable = true;
  fit.variance = fit.cost / static_cast<double>(N - m);
  const MatrixXd inverse = modes.eigenvectors() * modes.eigenvalues().cwiseInverse().asDiagonal() * modes.eigenvectors().transpose();
  for (Eigen::Index k = 0; k < m; ++k) {
    const Eigen::Index i = free[static_cast<std::size_t>(k)];
    fit.deviation[i] = std::sqrt(fit.variance * inverse(k, k)) / norm[k];
    for (Eigen::Index l = 0; l < m; ++l) {
      const Eigen::Index j = free[static_cast<std::size_t>(l)];
      fit.covariance(i, j) = fit.variance * inverse(k, l) / (norm[k] * norm[l]);
      fit.correlation(i, j) = inverse(k, l) / std::sqrt(inverse(k, k) * inverse(l, l));
    }
  }
}

}

LeastSquaresFit fit_least_squares(const Residuals& residuals, const std::vector<BoundedParameter>& parameters,
                                  const LeastSquaresOptions& options) {
  validate(parameters, options);
  Problem problem{residuals, parameters};
  VectorXd x(static_cast<Eigen::Index>(parameters.size()));
  for (Eigen::Index i = 0; i < x.size(); ++i) x[i] = problem.bound(i).start;
  const auto r = problem.at(x);
  if (!r) throw Error("moindres carrés : le modèle n'a pas de valeur aux paramètres de départ");
  if (r->size() == 0) throw Error("moindres carrés : aucune mesure");
  Search search{problem, options, x, *r, r->squaredNorm()};
  if (options.global) search.evolve(*options.global);
  LeastSquaresFit fit;
  search.descend(fit);
  fit.x = search.x, fit.residuals = search.r, fit.cost = search.cost;
  estimate(problem, options.difference, fit);
  fit.evaluations = problem.evaluations;
  return fit;
}

}
