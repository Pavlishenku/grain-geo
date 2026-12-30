#include "grain/geo/heat.h"

#include <cmath>
#include <string>

#include "grain/errors.h"
#include "grain/geo/heat_system.h"

namespace grain::geo {

namespace {

constexpr int kHalvings = 8;

void check(bool ok, const std::string& msg) { require(ok, "thermique : " + msg); }

double free_norm(const HeatSystem& sys, const Eigen::VectorXd& r) {
  double sum = 0;
  for (std::size_t i = 0; i < sys.size(); ++i)
    if (sys.free_index()[i] >= 0) sum += r(static_cast<Eigen::Index>(i)) * r(static_cast<Eigen::Index>(i));
  return std::sqrt(sum);
}

HeatSolution solve_step(const HeatSystem& sys, Eigen::VectorXd& X, const Eigen::VectorXd& previous, const HeatSystem::Step& step,
                        const HeatOptions& options) {
  sys.impose(X, step.t1);
  Eigen::SparseMatrix<double> K;
  Eigen::VectorXd r = sys.residual(X, previous, step, &K);
  for (int k = 1; k <= options.max_iterations; ++k) {
    Eigen::VectorXd d = solve_free(K, -r, sys.free_index(), sys.free_count(), "thermique");
    sys.follow_masters(d);
    const double size = d.lpNorm<Eigen::Infinity>(), before = free_norm(sys, r);
    const bool last = sys.linear() || size <= options.tolerance;
    Eigen::VectorXd next = X + d;
    r = sys.residual(next, previous, step, last ? nullptr : &K);
    for (int h = 0; h < kHalvings && !last && free_norm(sys, r) > before; ++h) {
      d /= 2, next = X + d;
      r = sys.residual(next, previous, step, &K);
    }
    X = next;
    if (last) {
      HeatSolution out = sys.solution(X, previous, r, step);
      out.iterations = k;
      return out;
    }
  }
  check(false, "pas de convergence en " + std::to_string(options.max_iterations) + " itérations (t = " + std::to_string(step.t1) +
                   " s) : réduire le pas de temps ou élargir la courbe de gel");
  return {};
}

HeatSolution startup(const HeatSystem& sys, Eigen::VectorXd& X, double t0, double t1, const HeatOptions& options) {
  const int m = options.startup_steps;
  HeatSolution out;
  std::vector<double> mean(sys.nodes(), 0.0);
  double stored = 0;
  int iterations = 0;
  for (int j = 1; j <= m; ++j) {
    const Eigen::VectorXd previous = X;
    out = solve_step(sys, X, previous, {t0 + (t1 - t0) * (j - 1) / m, j == m ? t1 : t0 + (t1 - t0) * j / m, 1, true}, options);
    for (std::size_t i = 0; i < mean.size(); ++i) mean[i] += out.outflow[i] / m;
    stored += out.stored, iterations += out.iterations;
  }
  out.outflow = std::move(mean), out.stored = stored, out.iterations = iterations;
  return out;
}

}

void validate(const HeatOptions& o) {
  check(o.theta >= 0.5 && o.theta <= 1, "theta doit être dans [1/2, 1]");
  check(std::isfinite(o.tolerance) && o.tolerance > 0, "la tolérance doit être > 0 [K]");
  check(o.max_iterations > 0, "au moins une itération");
  check(o.startup_steps >= 0, "le nombre de pas de démarrage doit être >= 0");
}

HeatSolution advance_heat(const HeatSystem& sys, Eigen::VectorXd& X, double t0, double t1, bool first, const HeatOptions& options) {
  if (first && options.theta < 1 && options.startup_steps > 0) return startup(sys, X, t0, t1, options);
  Eigen::VectorXd previous = X;
  if (options.theta < 1) sys.impose(previous, t0);
  return solve_step(sys, X, previous, {t0, t1, options.theta, true}, options);
}

HeatSolution steady_heat(const HeatProblem& problem, const HeatOptions& options, const std::vector<double>& start) {
  validate(options);
  const HeatSystem sys(problem, options.stabilized);
  check(sys.held(), "régime permanent indéterminé : il faut une température imposée, un échange avec l'air ou un échangeur");
  check(start.empty() || start.size() == sys.nodes(), "état initial : une température par nœud");
  for (double v : start) check(std::isfinite(v), "état initial non fini");
  Eigen::VectorXd X = sys.unknowns(start.empty() ? std::vector<double>(sys.nodes(), 0.0) : start);
  return solve_step(sys, X, X, {0, 0, 1, false}, options);
}

std::vector<HeatSolution> transient_heat(const HeatProblem& problem, const std::vector<double>& initial,
                                         const std::vector<double>& times, const HeatOptions& options) {
  validate(options);
  const HeatSystem sys(problem, options.stabilized);
  check(initial.size() == sys.nodes(), "état initial : une température par nœud");
  for (double v : initial) check(std::isfinite(v), "état initial non fini");
  check(times.size() >= 2, "au moins deux instants");
  for (std::size_t k = 1; k < times.size(); ++k)
    check(std::isfinite(times[k - 1]) && std::isfinite(times[k]) && times[k] > times[k - 1], "les instants croissent strictement");
  Eigen::VectorXd X = sys.unknowns(initial);
  std::vector<HeatSolution> out;
  for (std::size_t k = 1; k < times.size(); ++k) out.push_back(advance_heat(sys, X, times[k - 1], times[k], k == 1, options));
  return out;
}

std::vector<double> geothermal_temperatures(const Mesh& mesh, double surface_temperature, double y_surface, double gradient) {
  check(std::isfinite(surface_temperature) && std::isfinite(y_surface) && std::isfinite(gradient), "gradient géothermique non fini");
  std::vector<double> T;
  for (const Point2& p : mesh.nodes) T.push_back(surface_temperature + gradient * (y_surface - p.y));
  return T;
}

std::vector<HeatPoint> heat_points(const HeatProblem& problem, const std::vector<double>& T) {
  return HeatSystem(problem, true).points(T);
}

}
