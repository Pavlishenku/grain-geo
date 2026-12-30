#include "grain/geo/transport.h"

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"
#include "grain/geo/advection.h"
#include "grain/geo/flow_system.h"
#include "grain/geo/mesh_edges.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

namespace {

constexpr int kEdgePoints = 5;

void check(bool ok, const std::string& msg) {
  if (!ok) throw Error("transport : " + msg);
}

void validate(const TransportMaterial& m, std::size_t k) {
  const std::string who = "matériau " + std::to_string(k + 1);
  check(std::isfinite(m.longitudinal_dispersivity) && m.longitudinal_dispersivity >= 0 &&
            std::isfinite(m.transverse_dispersivity) && m.transverse_dispersivity >= 0,
        who + " : les dispersivités alpha_L et alpha_T doivent être >= 0 [m]");
  check(std::isfinite(m.diffusion) && m.diffusion >= 0, who + " : la diffusion D_m doit être >= 0 [m2/s]");
  check(std::isfinite(m.retardation) && m.retardation >= 1, who + " : le retard R doit être >= 1");
  check(std::isfinite(m.decay) && m.decay >= 0, who + " : la décroissance lambda doit être >= 0 [1/s]");
}

Eigen::Matrix2d dispersion(const TransportMaterial& m, const PointWater& w) {
  const double speed = w.q.norm();
  Eigen::Matrix2d D = (m.transverse_dispersivity * speed + w.theta * m.diffusion) * Eigen::Matrix2d::Identity();
  if (speed > 0) D += (m.longitudinal_dispersivity - m.transverse_dispersivity) * w.q * w.q.transpose() / speed;
  return D;
}

bool on_support(const LineSupport& s, const std::vector<Point2>& x, double tol) {
  return std::all_of(x.begin(), x.end(), [&](const Point2& p) { return s.contains(p, tol); });
}

class TransportSystem {
 public:
  explicit TransportSystem(const TransportProblem& p, bool stabilized);
  void step(std::vector<double>& c, double t0, double t1, double theta, TransportSolution& out) const;
  double mass(const std::vector<double>& c) const;
  std::size_t size() const { return n_; }

 private:
  void assemble_volume(const TransportProblem& p, bool stabilized);
  void assemble_boundaries(const TransportProblem& p);
  Eigen::VectorXd fluxes(double t) const;
  void impose(std::vector<double>& c, double t) const;

  FlowSystem sys_;
  std::size_t n_ = 0;
  std::vector<bool> fixed_;
  std::vector<int> concentration_of_;
  std::vector<TransportBoundary> boundaries_;
  struct UnitFlux {
    std::size_t node, boundary;
    double value;
  };
  std::vector<UnitFlux> flux_units_;
  Eigen::SparseMatrix<double> M_, A_;
  Eigen::VectorXd mass_weight_;
};

TransportSystem::TransportSystem(const TransportProblem& p, bool stabilized)
    : sys_(mesh_flow_field(p.flow), p.flow.materials,
           FlowConditions{p.flow.boundaries, p.flow.wells, p.flow.interfaces}, p.flow.gamma_w) {
  n_ = sys_.size();
  check(p.p_w.size() == n_, "état de l'écoulement : une pression par nœud");
  for (double v : p.p_w) check(std::isfinite(v), "état de l'écoulement non fini");
  check(p.materials.size() == p.flow.materials.size(), "un matériau de transport par matériau de l'écoulement");
  for (std::size_t k = 0; k < p.materials.size(); ++k) validate(p.materials[k], k);
  fixed_.assign(n_, true);
  for (const FlowFieldElement& fe : sys_.field().elements)
    for (int i : fe.nodes) fixed_[sys_.master(static_cast<std::size_t>(i))] = false;
  concentration_of_.assign(n_, -1);
  boundaries_ = p.boundaries;
  assemble_volume(p, stabilized);
  assemble_boundaries(p);
}

void TransportSystem::assemble_volume(const TransportProblem& p, bool stabilized) {
  const FlowField& field = sys_.field();
  const TriangleElement& el = triangle_element(p.flow.mesh.element_type);
  const std::vector<NaturalPoint>& rule = triangle_element(ElementType::T15).stress_points;
  const double gw = p.flow.gamma_w;
  std::vector<Eigen::Triplet<double>> tm, ta;
  mass_weight_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_));
  for (const FlowFieldElement& fe : field.elements) {
    const FlowMaterial& fm = p.flow.materials[static_cast<std::size_t>(fe.material)];
    const TransportMaterial& tmat = p.materials[static_cast<std::size_t>(fe.material)];
    const int nn = static_cast<int>(fe.nodes.size());
    std::vector<Point2> x;
    Eigen::VectorXd pe(nn);
    for (int i = 0; i < nn; ++i) {
      const std::size_t g = static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(i)]);
      x.push_back(field.nodes[g]);
      pe(i) = p.p_w[g];
    }
    Eigen::MatrixXd Me = Eigen::MatrixXd::Zero(nn, nn), Ae = Eigen::MatrixXd::Zero(nn, nn);
    Eigen::VectorXd we = Eigen::VectorXd::Zero(nn);
    for (const NaturalPoint& np : rule) {
      const ElementPoint ep = element_point(el, x, np.xi, np.eta);
      double dV = np.weight * ep.J.determinant();
      if (field.axisymmetric) {
        check(ep.x.x > 0, "point d'intégration à r <= 0 en axisymétrie");
        dV *= ep.x.x;
      }
      const PointWater w = point_water(fm, ep, pe, gw);
      check(w.theta > 0, "teneur en eau nulle");
      const Eigen::Matrix2d D = dispersion(tmat, w);
      const double Rt = tmat.retardation * w.theta;
      double tau = 0;
      if (stabilized) {
        const double speed = w.q.norm() / Rt;
        const double kappa = (tmat.longitudinal_dispersivity * w.q.norm() + w.theta * tmat.diffusion) / Rt;
        tau = supg_tau(speed, kappa, streamline_length(x, w.q) / el.order);
      }
      const Eigen::VectorXd advect = ep.grad * w.q;
      const Eigen::VectorXd W = ep.N + tau / Rt * advect;
      Eigen::VectorXd disp_residual(nn);
      for (int j = 0; j < nn; ++j) {
        double v = -(D.cwiseProduct(ep.hessian[static_cast<std::size_t>(j)])).sum();
        if (field.axisymmetric) v -= (D.row(0) * ep.grad.row(j).transpose())(0) / ep.x.x;
        disp_residual(j) = v;
      }
      const Eigen::VectorXd reaction_and_advection = advect + tmat.decay * w.theta * ep.N;
      Me += dV * W * (Rt * ep.N).transpose();
      Ae += dV * (W * reaction_and_advection.transpose() + ep.grad * D * ep.grad.transpose() +
                  tau / Rt * advect * disp_residual.transpose());
      we += dV * Rt * ep.N;
    }
    for (int i = 0; i < nn; ++i) {
      const auto gi = static_cast<int>(sys_.master(static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(i)])));
      mass_weight_(gi) += we(i);
      for (int j = 0; j < nn; ++j) {
        const auto gj = static_cast<int>(sys_.master(static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(j)])));
        tm.emplace_back(gi, gj, Me(i, j));
        ta.emplace_back(gi, gj, Ae(i, j));
      }
    }
  }
  M_.resize(static_cast<Eigen::Index>(n_), static_cast<Eigen::Index>(n_));
  A_.resize(static_cast<Eigen::Index>(n_), static_cast<Eigen::Index>(n_));
  M_.setFromTriplets(tm.begin(), tm.end());
  A_.setFromTriplets(ta.begin(), ta.end());
}

void TransportSystem::assemble_boundaries(const TransportProblem& p) {
  const FlowField& field = sys_.field();
  const TriangleElement& el = triangle_element(p.flow.mesh.element_type);
  const GaussRule gauss = gauss_legendre(kEdgePoints);
  const double tol = sys_.tolerance();
  const std::vector<BoundaryEdge> edges = boundary_edges(field, el);
  std::vector<Eigen::Triplet<double>> tb;
  for (std::size_t b = 0; b < boundaries_.size(); ++b) {
    const TransportBoundary& c = boundaries_[b];
    const std::string who = "condition " + std::to_string(b + 1);
    check(std::hypot(c.b.x - c.a.x, c.b.y - c.a.y) > tol, who + " de longueur nulle");
    check(std::isfinite(c.value) && std::isfinite(c.arc_angle), who + " : valeur non finie");
    try {
      (void)time_variation(c.variation, 0.0);
    } catch (const Error& e) {
      check(false, who + " : " + e.what());
    }
    const LineSupport support(c.a, c.b, c.arc_angle, "transport : " + who);
    bool found = false;
    for (const BoundaryEdge& be : edges) {
      if (!on_support(support, be.edge->geometry, tol)) continue;
      found = true;
      const FlowFieldElement& fe = field.elements[be.element];
      if (c.kind == TransportBoundary::Kind::Concentration) {
        for (int i : be.edge->nodes) concentration_of_[sys_.master(static_cast<std::size_t>(i))] = static_cast<int>(b);
        continue;
      }
      const FlowMaterial& fm = p.flow.materials[static_cast<std::size_t>(fe.material)];
      const int nn = static_cast<int>(fe.nodes.size());
      std::vector<Point2> x;
      Eigen::VectorXd pe(nn);
      for (int i = 0; i < nn; ++i) {
        const std::size_t g = static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(i)]);
        x.push_back(field.nodes[g]);
        pe(i) = p.p_w[g];
      }
      const double* c0 = kTriangleCorner[be.k];
      const double* c1 = kTriangleCorner[(be.k + 1) % 3];
      Eigen::MatrixXd Be = Eigen::MatrixXd::Zero(nn, nn);
      Eigen::VectorXd fe_unit = Eigen::VectorXd::Zero(nn);
      for (std::size_t g = 0; g < gauss.abscissa.size(); ++g) {
        const double t = (gauss.abscissa[g] + 1) / 2;
        const ElementPoint ep = element_point(el, x, c0[0] + t * (c1[0] - c0[0]), c0[1] + t * (c1[1] - c0[1]));
        const Eigen::Vector2d tangent = ep.J * Eigen::Vector2d(c1[0] - c0[0], c1[1] - c0[1]);
        const Eigen::Vector2d normal = Eigen::Vector2d(tangent(1), -tangent(0)) / tangent.norm();
        double dS = gauss.weight[g] / 2 * tangent.norm();
        if (field.axisymmetric) dS *= ep.x.x;
        const double q_n = point_water(fm, ep, pe, p.flow.gamma_w).q.dot(normal);
        Be -= dS * q_n * ep.N * ep.N.transpose();
        fe_unit += dS * ep.N;
      }
      for (int i = 0; i < nn; ++i) {
        const std::size_t gi = sys_.master(static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(i)]));
        if (fe_unit(i) != 0) flux_units_.push_back({gi, b, fe_unit(i)});
        for (int j = 0; j < nn; ++j)
          if (Be(i, j) != 0)
            tb.emplace_back(static_cast<int>(gi),
                            static_cast<int>(sys_.master(static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(j)]))),
                            Be(i, j));
      }
    }
    check(found, who + " : aucune arête du bord du domaine actif sur son support");
  }
  for (std::size_t i = 0; i < n_; ++i)
    if (concentration_of_[i] >= 0) fixed_[i] = true;
  Eigen::SparseMatrix<double> B(static_cast<Eigen::Index>(n_), static_cast<Eigen::Index>(n_));
  B.setFromTriplets(tb.begin(), tb.end());
  A_ += B;
}

Eigen::VectorXd TransportSystem::fluxes(double t) const {
  Eigen::VectorXd f = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_));
  for (const UnitFlux& u : flux_units_) {
    const TransportBoundary& c = boundaries_[u.boundary];
    f(static_cast<Eigen::Index>(u.node)) += u.value * (c.value + time_variation(c.variation, t));
  }
  return f;
}

void TransportSystem::impose(std::vector<double>& c, double t) const {
  for (std::size_t i = 0; i < n_; ++i) {
    if (!fixed_[i]) continue;
    const int b = concentration_of_[i];
    c[i] = b < 0 ? 0.0 : boundaries_[static_cast<std::size_t>(b)].value +
                            time_variation(boundaries_[static_cast<std::size_t>(b)].variation, t);
  }
}

void TransportSystem::step(std::vector<double>& c, double t0, double t1, double theta, TransportSolution& out) const {
  const double dt = t1 - t0;
  const auto n = static_cast<Eigen::Index>(n_);
  std::vector<double> start = c;
  impose(start, t0);
  for (std::size_t i = 0; i < n_; ++i) start[i] = start[sys_.master(i)];
  Eigen::VectorXd c0(n);
  for (Eigen::Index i = 0; i < n; ++i) c0(i) = start[static_cast<std::size_t>(i)];
  std::vector<double> next = c;
  impose(next, t1);
  for (std::size_t i = 0; i < n_; ++i) next[i] = next[sys_.master(i)];
  const Eigen::VectorXd f = theta * fluxes(t1) + (1 - theta) * fluxes(t0);
  const Eigen::SparseMatrix<double> K = M_ / dt + theta * A_;
  const Eigen::VectorXd known = M_ * c0 / dt - (1 - theta) * (A_ * c0) - f;
  std::vector<int> index(n_, -1);
  int nf = 0;
  for (std::size_t i = 0; i < n_; ++i)
    if (!fixed_[i] && sys_.master(i) == i) index[i] = nf++;
  Eigen::VectorXd c1(n);
  for (std::size_t i = 0; i < n_; ++i) c1(static_cast<Eigen::Index>(i)) = index[i] >= 0 ? 0.0 : next[i];
  for (std::size_t i = 0; i < n_; ++i)
    if (sys_.master(i) != i) c1(static_cast<Eigen::Index>(i)) = 0;
  c1 += solve_free(K, known - K * c1, index, nf, "transport");
  for (std::size_t i = 0; i < n_; ++i) c1(static_cast<Eigen::Index>(i)) = c1(static_cast<Eigen::Index>(sys_.master(i)));
  const Eigen::VectorXd residual = K * c1 - known;
  out.outflow.assign(n_, 0.0);
  for (std::size_t i = 0; i < n_; ++i) {
    const auto k = static_cast<Eigen::Index>(i);
    out.outflow[i] = f(k) - (index[i] >= 0 ? 0.0 : residual(k));
  }
  for (Eigen::Index i = 0; i < n; ++i) c[static_cast<std::size_t>(i)] = c1(i);
}

double TransportSystem::mass(const std::vector<double>& c) const {
  double m = 0;
  for (std::size_t i = 0; i < n_; ++i) m += mass_weight_(static_cast<Eigen::Index>(i)) * c[i];
  return m;
}

}

Eigen::Matrix2d transport_hessian(const TriangleElement& element, const std::vector<Point2>& nodes, double xi,
                                  double eta, const std::vector<double>& f) {
  check(static_cast<int>(nodes.size()) == element.nodes && f.size() == nodes.size(), "une valeur par nœud");
  const ElementPoint p = element_point(element, nodes, xi, eta);
  Eigen::Matrix2d H = Eigen::Matrix2d::Zero();
  for (std::size_t i = 0; i < f.size(); ++i) H += f[i] * p.hessian[i];
  return H;
}

std::vector<TransportSolution> transient_transport(const TransportProblem& problem, const std::vector<double>& initial,
                                                   const std::vector<double>& times, const TransportOptions& options) {
  check(options.theta >= 0.5 && options.theta <= 1, "theta doit être dans [1/2, 1]");
  const TransportSystem sys(problem, options.stabilized);
  check(initial.size() == sys.size(), "état initial : une concentration par nœud");
  for (double v : initial) check(std::isfinite(v), "état initial non fini");
  check(times.size() >= 2, "au moins deux instants");
  for (std::size_t k = 1; k < times.size(); ++k)
    check(std::isfinite(times[k]) && times[k] > times[k - 1], "les instants croissent strictement");
  check(options.startup_steps >= 0, "le nombre de pas de démarrage doit être >= 0");
  std::vector<double> c = initial;
  std::vector<TransportSolution> out;
  for (std::size_t k = 1; k < times.size(); ++k) {
    TransportSolution s;
    if (k == 1 && options.theta < 1 && options.startup_steps > 0) {
      const int m = options.startup_steps;
      std::vector<double> mean(sys.size(), 0.0);
      for (int j = 1; j <= m; ++j) {
        const double t0 = times[0] + (times[1] - times[0]) * (j - 1) / m, t1 = times[0] + (times[1] - times[0]) * j / m;
        sys.step(c, t0, t1, 1.0, s);
        for (std::size_t i = 0; i < mean.size(); ++i) mean[i] += s.outflow[i] / m;
      }
      s.outflow = mean;
    } else {
      sys.step(c, times[k - 1], times[k], options.theta, s);
    }
    s.time = times[k];
    s.c = c;
    s.mass = sys.mass(c);
    out.push_back(std::move(s));
  }
  return out;
}

}
