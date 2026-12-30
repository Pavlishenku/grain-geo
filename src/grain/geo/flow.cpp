#include "grain/geo/flow.h"

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string>

#include "grain/core.h"
#include "grain/geo/flow_system.h"

namespace grain::geo {

namespace {

constexpr double kPressureScaleHead = 1.0;

void check(bool ok, const std::string& msg) {
  if (!ok) throw Error("écoulement : " + msg);
}

FlowSystem flow_system(const FlowProblem& p) {
  return FlowSystem(mesh_flow_field(p), p.materials, FlowConditions{p.boundaries, p.wells, p.interfaces}, p.gamma_w);
}

FlowSolution iterate(FlowSystem& sys, std::vector<double> p, const std::vector<double>* previous, double dt,
                     const FlowOptions& o) {
  check(o.relaxation > 0 && o.relaxation <= 1, "la relaxation doit être dans ]0, 1]");
  check(o.theta >= 0.5 && o.theta <= 1, "theta doit être dans [1/2, 1]");
  check(o.tolerance > 0 && o.mass_balance_tolerance > 0 && o.max_iterations > 0, "options de convergence invalides");
  const std::size_t n = sys.size();
  std::vector<double> explicit_part;
  if (previous) explicit_part = sys.conduction(*previous);
  sys.impose(p);
  FlowSolution sol;
  for (int it = 1; it <= o.max_iterations; ++it) {
    const FlowSystem::Assembly a =
        sys.assemble(p, previous, dt, o.theta, previous ? &explicit_part : nullptr);
    std::vector<int> index(n, -1);
    int nf = 0;
    for (std::size_t i = 0; i < n; ++i)
      if (!sys.fixed(i)) index[i] = nf++;
    Eigen::VectorXd delta = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
    if (nf > 0) {
      std::vector<Eigen::Triplet<double>> t;
      for (const auto& e : a.K) {
        const int r = index[static_cast<std::size_t>(e.row())], c = index[static_cast<std::size_t>(e.col())];
        if (r >= 0 && c >= 0) t.emplace_back(r, c, e.value());
      }
      Eigen::SparseMatrix<double> K(nf, nf);
      K.setFromTriplets(t.begin(), t.end());
      Eigen::VectorXd rhs(nf);
      for (std::size_t i = 0; i < n; ++i)
        if (index[i] >= 0) rhs(index[i]) = -a.r(static_cast<Eigen::Index>(i));
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(K);
      check(solver.info() == Eigen::Success, "système singulier (domaine sans charge imposée ?)");
      const Eigen::VectorXd d = solver.solve(rhs);
      for (std::size_t i = 0; i < n; ++i)
        if (index[i] >= 0) delta(static_cast<Eigen::Index>(i)) = o.relaxation * d(index[i]);
    }
    double scale = 0;
    for (std::size_t i = 0; i < n; ++i) p[i] += delta(static_cast<Eigen::Index>(i)), scale = std::max(scale, std::abs(p[i]));
    const FlowSystem::Assembly after =
        sys.assemble(p, previous, dt, o.theta, previous ? &explicit_part : nullptr);
    const std::vector<double> out = sys.outflow(after.r, p);
    const double rate = previous ? after.storage / dt : 0.0;
    const double imbalance = sys.balance(out, rate);
    const bool changed = sys.update_switching(p, out);
    sys.impose(p);
    sol.iterations = it;
    sol.p_w = p;
    sol.outflow = out;
    sol.mass_balance_error = imbalance;
    const double change = delta.cwiseAbs().maxCoeff();
    const double pressure_scale = std::max(scale, kPressureScaleHead * sys.gamma_w());
    if (!changed && change <= o.tolerance * pressure_scale && imbalance <= o.mass_balance_tolerance) return sol;
  }
  check(false, "pas de convergence en " + std::to_string(o.max_iterations) + " itérations (écart de bilan " +
                   std::to_string(sol.mass_balance_error) + ")");
  return sol;
}

}

FlowSolution steady_flow(const FlowProblem& problem, const FlowOptions& options, const std::vector<double>& start) {
  FlowSystem sys = flow_system(problem);
  check(sys.any_fixed(), "le régime permanent demande une charge imposée, un suintement ou un drain");
  check(start.empty() || start.size() == sys.size(), "état initial : une pression par nœud");
  sys.hold_switching();
  std::vector<double> p = start.empty() ? std::vector<double>(sys.size(), 0.0) : start;
  return iterate(sys, p, nullptr, 1.0, options);
}

std::vector<FlowSolution> transient_flow(const FlowProblem& problem, const std::vector<double>& initial,
                                         const std::vector<double>& times, const FlowOptions& options) {
  FlowSystem sys = flow_system(problem);
  check(initial.size() == sys.size(), "état initial : une pression par nœud");
  check(times.size() >= 2, "au moins deux instants");
  for (std::size_t k = 1; k < times.size(); ++k)
    check(std::isfinite(times[k]) && times[k] > times[k - 1], "les instants croissent strictement");
  sys.hold_switching();
  std::vector<FlowSolution> out;
  std::vector<double> previous = initial;
  check(options.startup_steps >= 0, "le nombre de pas de démarrage doit être >= 0");
  for (std::size_t k = 1; k < times.size(); ++k) {
    if (k == 1 && options.theta < 1 && options.startup_steps > 0) {
      FlowOptions implicit = options;
      implicit.theta = 1;
      const int m = options.startup_steps;
      FlowSolution s;
      int iterations = 0;
      for (int j = 1; j <= m; ++j) {
        const double t_new = times[0] + (times[1] - times[0]) * j / m, t_old = times[0] + (times[1] - times[0]) * (j - 1) / m;
        sys.set_values(t_new, t_old, 1.0);
        s = iterate(sys, previous, &previous, t_new - t_old, implicit);
        iterations += s.iterations;
        previous = s.p_w;
      }
      s.time = times[1], s.iterations = iterations;
      out.push_back(std::move(s));
      continue;
    }
    sys.set_values(times[k], times[k - 1], options.theta);
    FlowSolution s = iterate(sys, previous, &previous, times[k] - times[k - 1], options);
    s.time = times[k];
    previous = s.p_w;
    out.push_back(std::move(s));
  }
  return out;
}

std::vector<FlowPoint> flow_points(const FlowProblem& problem, const std::vector<double>& p_w) {
  FlowSystem sys = flow_system(problem);
  check(p_w.size() == sys.size(), "une pression par nœud");
  std::vector<FlowPoint> out;
  const double gw = problem.gamma_w;
  for (const FlowFieldElement& fe : sys.field().elements) {
    const FlowMaterial& m = sys.materials()[static_cast<std::size_t>(fe.material)];
    const int nn = static_cast<int>(fe.nodes.size());
    Eigen::VectorXd pe(nn);
    for (int i = 0; i < nn; ++i) pe(i) = p_w[static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(i)])];
    for (const FlowFieldPoint& gp : fe.points) {
      FlowPoint f;
      f.element = fe.element;
      f.x = gp.x;
      f.p_w = gp.N.head(nn).dot(pe);
      f.head = gp.x.y + f.p_w / gw;
      const HydraulicState s = hydraulic_state(m.hydraulic, f.p_w, gw);
      f.S = s.S, f.k_rel = s.k_rel;
      f.q = {-s.k_rel * m.k_x / gw * gp.grad.col(0).dot(pe),
             -s.k_rel * m.k_y / gw * (gp.grad.col(1).dot(pe) + gw)};
      out.push_back(f);
    }
  }
  return out;
}

namespace {

std::vector<std::array<int, 3>> lattice_triangles(const TriangleElement& el) {
  const int P = el.order;
  const auto node = [&](int i, int j, int k) {
    for (std::size_t n = 0; n < el.node_index.size(); ++n)
      if (el.node_index[n] == std::array<int, 3>{i, j, k}) return static_cast<int>(n);
    return -1;
  };
  std::vector<std::array<int, 3>> out;
  for (int i = 0; i < P; ++i)
    for (int j = 0; i + j < P; ++j) {
      const int k = P - 1 - i - j;
      out.push_back({node(i + 1, j, k), node(i, j + 1, k), node(i, j, k + 1)});
      if (k >= 1) out.push_back({node(i, j + 1, k), node(i + 1, j, k), node(i + 1, j + 1, k - 1)});
    }
  return out;
}

}

std::vector<FreeSurfaceSegment> free_surface(const FlowProblem& problem, const std::vector<double>& p_w) {
  FlowSystem sys = flow_system(problem);
  check(p_w.size() == sys.size(), "une pression par nœud");
  const TriangleElement& el = triangle_element(problem.mesh.element_type);
  const auto triangles = lattice_triangles(el);
  std::vector<FreeSurfaceSegment> out;
  for (const FlowFieldElement& fe : sys.field().elements) {
    const auto& nodes = problem.mesh.elements[static_cast<std::size_t>(fe.element)];
    for (const auto& t : triangles) {
      std::array<Point2, 3> x;
      std::array<double, 3> v;
      for (int c = 0; c < 3; ++c) {
        const auto n = static_cast<std::size_t>(nodes[static_cast<std::size_t>(t[static_cast<std::size_t>(c)])]);
        x[static_cast<std::size_t>(c)] = problem.mesh.nodes[n], v[static_cast<std::size_t>(c)] = p_w[n];
      }
      std::vector<Point2> cut;
      for (int c = 0; c < 3; ++c) {
        const auto a = static_cast<std::size_t>(c), b = static_cast<std::size_t>((c + 1) % 3);
        if ((v[a] >= 0) == (v[b] >= 0)) continue;
        const double s = v[a] / (v[a] - v[b]);
        cut.push_back({x[a].x + s * (x[b].x - x[a].x), x[a].y + s * (x[b].y - x[a].y)});
      }
      if (cut.size() == 2 && (cut[0].x != cut[1].x || cut[0].y != cut[1].y)) out.push_back({cut[0], cut[1]});
    }
  }
  return out;
}

double boundary_outflow(const FlowProblem& problem, const FlowSolution& solution, const Point2& a, const Point2& b,
                        double arc_angle) {
  check(solution.outflow.size() == problem.mesh.nodes.size(), "solution d'un autre maillage");
  const double tol = kFlowSupportTolerance * flow_extent(problem.mesh.nodes);
  const LineSupport support(a, b, arc_angle, "écoulement : section");
  double q = 0;
  for (std::size_t i = 0; i < problem.mesh.nodes.size(); ++i)
    if (support.contains(problem.mesh.nodes[i], tol)) q += solution.outflow[i];
  return q;
}

}
