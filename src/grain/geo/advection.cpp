#include "grain/geo/advection.h"

#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>

#include "grain/errors.h"

namespace grain::geo {

namespace {

constexpr double kSmallPeclet = 1e-3;

}

ElementPoint element_point(const TriangleElement& el, const std::vector<Point2>& x, double xi, double eta) {
  ElementPoint p;
  ShapeGradient dN;
  ShapeHessian H;
  triangle_shape(el, xi, eta, p.N, dN);
  triangle_shape_hessian(el, xi, eta, H);
  p.J.setZero();
  Eigen::Matrix2d Hx = Eigen::Matrix2d::Zero(), Hy = Eigen::Matrix2d::Zero();
  for (int j = 0; j < el.nodes; ++j) {
    const Point2& xj = x[static_cast<std::size_t>(j)];
    p.J(0, 0) += xj.x * dN(j, 0), p.J(0, 1) += xj.x * dN(j, 1);
    p.J(1, 0) += xj.y * dN(j, 0), p.J(1, 1) += xj.y * dN(j, 1);
    Eigen::Matrix2d h;
    h << H(j, 0), H(j, 1), H(j, 1), H(j, 2);
    Hx += xj.x * h, Hy += xj.y * h;
    p.x.x += p.N(j) * xj.x, p.x.y += p.N(j) * xj.y;
  }
  require(p.J.determinant() > 0, "élément de jacobien négatif ou nul");
  const Eigen::Matrix2d Ji = p.J.inverse();
  p.grad = dN * Ji;
  p.hessian.resize(static_cast<std::size_t>(el.nodes));
  for (int i = 0; i < el.nodes; ++i) {
    Eigen::Matrix2d h;
    h << H(i, 0), H(i, 1), H(i, 1), H(i, 2);
    p.hessian[static_cast<std::size_t>(i)] = Ji.transpose() * (h - p.grad(i, 0) * Hx - p.grad(i, 1) * Hy) * Ji;
  }
  return p;
}

PointWater point_water(const FlowMaterial& m, const ElementPoint& p, const Eigen::VectorXd& pe, double gamma_w) {
  const double p_w = p.N.dot(pe);
  const HydraulicState s = hydraulic_state(m.hydraulic, p_w, gamma_w);
  PointWater w;
  w.S = s.S, w.theta = m.porosity * s.S;
  w.q << -s.k_rel * m.k_x / gamma_w * p.grad.col(0).dot(pe),
      -s.k_rel * m.k_y / gamma_w * (p.grad.col(1).dot(pe) + gamma_w);
  return w;
}

double streamline_length(const std::vector<Point2>& x, const Eigen::Vector2d& q) {
  const double twice_area = (x[1].x - x[0].x) * (x[2].y - x[0].y) - (x[2].x - x[0].x) * (x[1].y - x[0].y);
  double sum = 0;
  for (int k = 0; k < 3; ++k) {
    const Point2& a = x[static_cast<std::size_t>((k + 1) % 3)];
    const Point2& b = x[static_cast<std::size_t>((k + 2) % 3)];
    sum += std::abs(q(0) * (a.y - b.y) + q(1) * (b.x - a.x)) / twice_area;
  }
  return sum > 0 ? 2 * q.norm() / sum : 0.0;
}

std::vector<BoundaryEdge> boundary_edges(const FlowField& field, const TriangleElement& el) {
  std::map<std::pair<int, int>, BoundaryEdge> by_corners;
  for (std::size_t e = 0; e < field.elements.size(); ++e)
    for (int k = 0; k < 3; ++k) {
      const std::vector<int> local = triangle_edge_nodes(el, k);
      const int a = field.elements[e].nodes[static_cast<std::size_t>(local.front())];
      const int b = field.elements[e].nodes[static_cast<std::size_t>(local.back())];
      by_corners[{std::min(a, b), std::max(a, b)}] = {nullptr, e, k};
    }
  std::vector<BoundaryEdge> out;
  for (const FlowFieldEdge& ed : field.edges) {
    if (ed.count != 1) continue;
    const int a = ed.nodes.front(), b = ed.nodes.back();
    BoundaryEdge be = by_corners.at({std::min(a, b), std::max(a, b)});
    be.edge = &ed;
    out.push_back(be);
  }
  return out;
}

double supg_tau(double speed, double kappa, double length) {
  if (speed <= 0 || length <= 0) return 0.0;
  if (kappa <= 0) return length / (2 * speed);
  const double Pe = speed * length / (2 * kappa);
  const double xi = Pe < kSmallPeclet ? Pe / 3 - Pe * Pe * Pe / 45 : 1 / std::tanh(Pe) - 1 / Pe;
  return length / (2 * speed) * xi;
}

Eigen::VectorXd solve_free(const Eigen::SparseMatrix<double>& K, const Eigen::VectorXd& b, const std::vector<int>& index,
                           int count, const char* who) {
  Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
  if (count == 0) return x;
  std::vector<Eigen::Triplet<double>> t;
  Eigen::VectorXd rhs(count);
  for (std::size_t i = 0; i < index.size(); ++i)
    if (index[i] >= 0) rhs(index[i]) = b(static_cast<Eigen::Index>(i));
  for (int k = 0; k < K.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(K, k); it; ++it) {
      const int r = index[static_cast<std::size_t>(it.row())], c = index[static_cast<std::size_t>(it.col())];
      if (r >= 0 && c >= 0) t.emplace_back(r, c, it.value());
    }
  Eigen::SparseMatrix<double> Kf(count, count);
  Kf.setFromTriplets(t.begin(), t.end());
  Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
  solver.compute(Kf);
  require(solver.info() == Eigen::Success, std::string(who) + " : système singulier");
  const Eigen::VectorXd xf = solver.solve(rhs);
  for (std::size_t i = 0; i < index.size(); ++i)
    if (index[i] >= 0) x(static_cast<Eigen::Index>(i)) = xf(index[i]);
  return x;
}

}
