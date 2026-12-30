#include "grain/geo/free_field.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/geo/phase_equations.h"

namespace grain::geo {

namespace {

constexpr double kColumnToleranceFraction = 0.1;
constexpr int kDivergenceCount = 3;

Eigen::Matrix<double, 4, Eigen::Dynamic> column_strain_matrix(const LinePoint& g) {
  const Eigen::Index n = g.dN.size();
  Eigen::Matrix<double, 4, Eigen::Dynamic> B = Eigen::Matrix<double, 4, Eigen::Dynamic>::Zero(4, 2 * n);
  for (Eigen::Index j = 0; j < n; ++j) {
    B(1, 2 * j + 1) = g.dN(j);
    B(3, 2 * j) = g.dN(j);
  }
  return B;
}

Stress4 total_change(const PointState& p) {
  Stress4 s = p.sigma;
  s(0) -= p.p_excess, s(1) -= p.p_excess, s(2) -= p.p_excess;
  return s;
}

Point2 point_on(const Mesh& mesh, const BoundaryEdge& edge, const LinePoint& g) {
  Point2 x{0, 0};
  for (std::size_t j = 0; j < edge.nodes.size(); ++j) {
    const Point2& q = mesh.nodes[static_cast<std::size_t>(edge.nodes[j])];
    x.x += g.N(static_cast<Eigen::Index>(j)) * q.x, x.y += g.N(static_cast<Eigen::Index>(j)) * q.y;
  }
  return x;
}

std::size_t nearest_point(const ElementGeometry& points, const Point2& x) {
  std::size_t best = 0;
  double d = std::numeric_limits<double>::infinity();
  for (std::size_t q = 0; q < points.size(); ++q) {
    const double dq = std::hypot(points[q].x.x - x.x, points[q].x.y - x.y);
    if (dq < d) d = dq, best = q;
  }
  return best;
}

}

FreeFieldColumn::FreeFieldColumn(const PhaseContext& ctx, const State& start, const std::vector<BoundaryEdge>& side,
                                 double outward, const std::vector<WaveProperties>& waves, const BaseMotion& base,
                                 const ColumnState* previous)
    : order_(triangle_element(ctx.mesh.element_type).order), outward_(outward),
      tolerance_(kColumnToleranceFraction * ctx.options.tolerance), max_iterations_(ctx.options.max_iterations) {
  set_edges(ctx, start, side, waves);
  ColumnState& s = committed_.s;
  const auto n = 2 * static_cast<Eigen::Index>(s.nodes.size());
  if (previous && previous->nodes == s.nodes) s = *previous;
  else {
    s.u = s.v = s.a = Eigen::VectorXd::Zero(n);
    const Point2& v0 = ctx.phase.dynamics.initial_velocity;
    for (Eigen::Index i = 0; i < n / 2; ++i) s.v(2 * i) = v0.x, s.v(2 * i + 1) = v0.y;
  }
  set_matrices(ctx, side, waves);
  const Eigen::VectorXd u0 = s.u;
  move_base(base, s, s);
  s.u = u0;
  committed_.balance = base_forces(base) - internal_forces(s) - C_ * s.v;
  const Eigen::VectorXd r = committed_.balance - M_ * s.a;
  const Eigen::VectorXd a = M_(free_, free_).ldlt().solve(Eigen::VectorXd(r(free_)));
  s.a(free_) += a;
  trial_ = committed_;
  start_ = s;
}

void FreeFieldColumn::set_edges(const PhaseContext& ctx, const State& start, const std::vector<BoundaryEdge>& side,
                                const std::vector<WaveProperties>& waves) {
  const Mesh& mesh = ctx.mesh;
  const DynamicBoundaries& b = ctx.phase.dynamics.boundaries;
  const ModelField models = model_field(ctx, 1.0);
  ColumnState& s = committed_.s;
  for (const BoundaryEdge& edge : side) {
    const auto e = static_cast<std::size_t>(edge.element);
    Edge out;
    if (s.nodes.empty()) s.nodes.push_back(edge.nodes.front());
    out.first = static_cast<int>(s.nodes.size()) - 1;
    s.nodes.insert(s.nodes.end(), edge.nodes.begin() + 1, edge.nodes.end());
    for (int n : edge.nodes) out.x.push_back(mesh.nodes[static_cast<std::size_t>(n)]);
    out.points = line_points(out.x, order_);
    out.c_n = b.c1 * waves[e].rho * waves[e].V_p();
    out.c_t = b.c2 * waves[e].rho * waves[e].V_s();
    ElementState points;
    std::vector<Stress4> origin;
    for (const LinePoint& g : out.points) {
      const std::size_t q = nearest_point(ctx.geometry[e], point_on(mesh, edge, g));
      out.models.push_back(models[e][q]);
      points.push_back(start.points[e][q]);
      out.damping.push_back(ctx.setup.material[e]->rayleigh.beta * vibration_tangent(models[e][q], points.back()));
      origin.push_back(total_change(points.back()));
    }
    for (std::size_t g = 0; g < origin.size(); ++g)
      scale_ += kRestForces * (column_strain_matrix(out.points[g]).transpose() * origin[g]).norm() * out.points[g].weight;
    s.points.push_back(points);
    s.origin.push_back(origin);
    edges_.push_back(std::move(out));
  }
}

void FreeFieldColumn::set_matrices(const PhaseContext& ctx, const std::vector<BoundaryEdge>& side,
                                   const std::vector<WaveProperties>& waves) {
  using Fixity = BoundaryConditions::Fixity;
  const auto n = 2 * static_cast<Eigen::Index>(committed_.s.nodes.size());
  M_ = Eigen::MatrixXd::Zero(n, n);
  C_ = Eigen::MatrixXd::Zero(n, n);
  for (std::size_t e = 0; e < edges_.size(); ++e) {
    const Edge& edge = edges_[e];
    const RayleighDamping& r = ctx.setup.material[static_cast<std::size_t>(side[e].element)]->rayleigh;
    const Eigen::Index i0 = 2 * edge.first;
    for (const LinePoint& g : line_points(edge.x, order_ + 1)) {
      const double m = density(ctx, side[e].element, point_on(ctx.mesh, side[e], g)) * g.weight;
      for (Eigen::Index i = 0; i <= order_; ++i)
        for (Eigen::Index j = 0; j <= order_; ++j)
          for (int k = 0; k < 2; ++k) {
            M_(i0 + 2 * i + k, i0 + 2 * j + k) += m * g.N(i) * g.N(j);
            C_(i0 + 2 * i + k, i0 + 2 * j + k) += r.alpha * m * g.N(i) * g.N(j);
          }
    }
    for (std::size_t g = 0; g < edge.points.size(); ++g) {
      const auto B = column_strain_matrix(edge.points[g]);
      C_.block(i0, i0, B.cols(), B.cols()) += B.transpose() * edge.damping[g] * B * edge.points[g].weight;
    }
  }
  K_ = stiffness(committed_.s.points, true);
  const DynamicBoundaries& b = ctx.phase.dynamics.boundaries;
  if (b.base == DynamicBoundaries::Base::Rigid) {
    if (ctx.setup.dynamics->base_fixity == Fixity::Full) moved_x_.push_back(0);
    if (ctx.setup.dynamics->base_fixity != Fixity::Free) moved_y_.push_back(1);
  } else {
    const WaveProperties& w = waves[static_cast<std::size_t>(side.front().element)];
    base_c_[0] = b.c2 * w.rho * w.V_s(), base_c_[1] = b.c1 * w.rho * w.V_p();
    C_(0, 0) += base_c_[0], C_(1, 1) += base_c_[1];
    incident_ = b.base == DynamicBoundaries::Base::Compliant;
  }
  for (int d = 0; d < static_cast<int>(n); ++d)
    if ((d != 0 || moved_x_.empty()) && (d != 1 || moved_y_.empty())) free_.push_back(d);
}

void FreeFieldColumn::move_base(const BaseMotion& base, const ColumnState& from, ColumnState& to) const {
  for (int d : moved_x_) to.u(d) = from.u(d) + base.x.u, to.v(d) = base.x.v, to.a(d) = base.x.a;
  for (int d : moved_y_) to.u(d) = from.u(d) + base.y.u, to.v(d) = base.y.v, to.a(d) = base.y.a;
}

Eigen::VectorXd FreeFieldColumn::base_forces(const BaseMotion& base) const {
  Eigen::VectorXd f = Eigen::VectorXd::Zero(M_.rows());
  if (incident_) f(0) = 2 * base_c_[0] * base.x.v, f(1) = 2 * base_c_[1] * base.y.v;
  return f;
}

Eigen::VectorXd FreeFieldColumn::internal_forces(const ColumnState& s) const {
  Eigen::VectorXd f = Eigen::VectorXd::Zero(M_.rows());
  for (std::size_t e = 0; e < edges_.size(); ++e)
    for (std::size_t g = 0; g < edges_[e].points.size(); ++g) {
      const auto B = column_strain_matrix(edges_[e].points[g]);
      f.segment(2 * edges_[e].first, B.cols()) +=
          B.transpose() * (total_change(s.points[e][g]) - s.origin[e][g]) * edges_[e].points[g].weight;
    }
  return f;
}

std::vector<ElementState> FreeFieldColumn::stresses(const Eigen::VectorXd& du, double dt) const {
  std::vector<ElementState> out = committed_.s.points;
  for (std::size_t e = 0; e < edges_.size(); ++e)
    for (std::size_t g = 0; g < edges_[e].points.size(); ++g) {
      const auto B = column_strain_matrix(edges_[e].points[g]);
      const Strain4 d = B * du.segment(2 * edges_[e].first, B.cols());
      out[e][g] = update_point(edges_[e].models[g], committed_.s.points[e][g], d, dt);
    }
  return out;
}

Eigen::MatrixXd FreeFieldColumn::stiffness(const std::vector<ElementState>& points, bool elastic) const {
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(M_.rows(), M_.rows());
  for (std::size_t e = 0; e < edges_.size(); ++e)
    for (std::size_t g = 0; g < edges_[e].points.size(); ++g) {
      const auto B = column_strain_matrix(edges_[e].points[g]);
      const Tangent4 D = elastic ? vibration_tangent(edges_[e].models[g], points[e][g]) : points[e][g].D;
      K.block(2 * edges_[e].first, 2 * edges_[e].first, B.cols(), B.cols()) +=
          B.transpose() * D * B * edges_[e].points[g].weight;
    }
  return K;
}

bool FreeFieldColumn::advance(const StepKinematics& k, const BaseMotion& base) {
  const ColumnState& old = committed_.s;
  Eigen::VectorXd du = Eigen::VectorXd::Zero(M_.rows());
  ColumnState moved = old;
  move_base(base, start_, moved);
  for (const auto* list : {&moved_x_, &moved_y_})
    for (int d : *list) du(d) = moved.u(d) - old.u(d);
  const Eigen::VectorXd f_ext = base_forces(base);
  const double w = 1 - k.alpha;
  const auto evaluate = [&] {
    trial_.s.points = stresses(du, k.dt);
    trial_.s.u = old.u + du;
    trial_.s.a = k.acceleration(du, old.v, old.a);
    trial_.s.v = k.velocity(old.v, old.a, trial_.s.a);
    for (const auto* list : {&moved_x_, &moved_y_})
      for (int d : *list) trial_.s.v(d) = moved.v(d), trial_.s.a(d) = moved.a(d);
    const Eigen::VectorXd inertia = M_ * trial_.s.a, f_int = internal_forces(trial_.s), damping = C_ * trial_.s.v;
    trial_.balance = f_ext - f_int - damping;
    scale_ = std::max(scale_, inertia.norm() + f_int.norm() + damping.norm());
    return Eigen::VectorXd((w * trial_.balance + k.alpha * committed_.balance - inertia)(free_));
  };
  trial_.s.origin = old.origin;
  trial_.s.nodes = old.nodes;
  Eigen::VectorXd r = evaluate();
  double previous = std::numeric_limits<double>::infinity();
  int growing = 0;
  for (int it = 1; it <= max_iterations_; ++it) {
    const Eigen::MatrixXd K = it == 1 ? K_ : stiffness(trial_.s.points, false);
    const Eigen::MatrixXd A = w * (K + k.damping_factor() * C_) + k.mass_factor() * M_;
    du(free_) += A(free_, free_).partialPivLu().solve(r);
    if (!du.allFinite()) return false;
    r = evaluate();
    const double error = scale_ > 0 ? r.norm() / scale_ : 0;
    if (error <= tolerance_) return true;
    growing = error > previous ? growing + 1 : 0;
    if (!std::isfinite(error) || growing >= kDivergenceCount) return false;
    previous = error;
  }
  return false;
}

void FreeFieldColumn::add_side_forces(bool trial, Eigen::VectorXd& f) const {
  const ColumnState& s = trial ? trial_.s : committed_.s;
  const auto dof = [&s](Eigen::Index node, int k) { return node_dof(s.nodes[static_cast<std::size_t>(node)], k); };
  for (std::size_t e = 0; e < edges_.size(); ++e) {
    const Edge& edge = edges_[e];
    for (std::size_t g = 0; g < edge.points.size(); ++g) {
      const auto B = column_strain_matrix(edge.points[g]);
      const Stress4 change = total_change(s.points[e][g]) - s.origin[e][g] + edge.damping[g] * B * s.v.segment(2 * edge.first, B.cols());
      for (Eigen::Index i = 0; i <= order_; ++i) {
        const double Ni = edge.points[g].N(i) * edge.points[g].weight * outward_;
        f(dof(edge.first + i, 0)) += Ni * change(0);
        f(dof(edge.first + i, 1)) += Ni * change(3);
      }
    }
    for (const LinePoint& g : line_points(edge.x, order_ + 1))
      for (Eigen::Index i = 0; i <= order_; ++i)
        for (Eigen::Index j = 0; j <= order_; ++j) {
          const double A = g.N(i) * g.N(j) * g.weight;
          f(dof(edge.first + i, 0)) += A * edge.c_n * s.v(2 * (edge.first + j));
          f(dof(edge.first + i, 1)) += A * edge.c_t * s.v(2 * (edge.first + j) + 1);
        }
  }
}

}
