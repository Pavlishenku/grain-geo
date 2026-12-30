#include "grain/geo/dynamic_model.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "grain/core.h"
#include "grain/geo/initial_stress.h"
#include "grain/geo/mesh_edges.h"
#include "grain/geo/phase_equations.h"

namespace grain::geo {

namespace {

using Side = DynamicBoundaries::Side;
using Base = DynamicBoundaries::Base;
using Fixity = BoundaryConditions::Fixity;

struct Box {
  double x_min, x_max, y_min, y_max;
};
Box bounding_box(const Mesh& mesh) {
  Box b{mesh.nodes[0].x, mesh.nodes[0].x, mesh.nodes[0].y, mesh.nodes[0].y};
  for (const Point2& q : mesh.nodes) {
    b.x_min = std::min(b.x_min, q.x), b.x_max = std::max(b.x_max, q.x);
    b.y_min = std::min(b.y_min, q.y), b.y_max = std::max(b.y_max, q.y);
  }
  return b;
}

using Triplets = std::vector<Eigen::Triplet<double>>;

void add_triplets(Triplets& out, const std::vector<int>& dofs, const Eigen::Ref<const Eigen::MatrixXd>& K, double factor) {
  if (factor == 0) return;
  for (std::size_t i = 0; i < dofs.size(); ++i)
    for (std::size_t j = 0; j < dofs.size(); ++j) {
      const double k = factor * K(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
      if (k != 0) out.emplace_back(dofs[i], dofs[j], k);
    }
}

Eigen::SparseMatrix<double> matrix_of(const Triplets& t, Eigen::Index n) {
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(t.begin(), t.end());
  return A;
}

std::vector<NaturalPoint> collapsed_rule(int n) {
  const GaussRule g = gauss_legendre(n);
  std::vector<NaturalPoint> out;
  for (std::size_t i = 0; i < g.abscissa.size(); ++i)
    for (std::size_t j = 0; j < g.abscissa.size(); ++j) {
      const double a = (1 + g.abscissa[i]) / 2, b = (1 + g.abscissa[j]) / 2;
      out.push_back({a, b * (1 - a), g.weight[i] * g.weight[j] * (1 - a) / 4});
    }
  return out;
}

Eigen::MatrixXd element_mass(const PhaseContext& ctx, std::size_t e, const std::vector<NaturalPoint>& rule) {
  const TriangleElement& el = triangle_element(ctx.mesh.element_type);
  const auto& nodes = ctx.mesh.elements[e];
  const auto n = static_cast<Eigen::Index>(nodes.size());
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n, n);
  for (const NaturalPoint& q : rule) {
    ShapeVector N;
    ShapeGradient dN;
    triangle_shape(el, q.xi, q.eta, N, dN);
    Eigen::Matrix2d J = Eigen::Matrix2d::Zero();
    Point2 x{0, 0};
    for (Eigen::Index i = 0; i < n; ++i) {
      const Point2& xi = ctx.mesh.nodes[static_cast<std::size_t>(nodes[static_cast<std::size_t>(i)])];
      x.x += N(i) * xi.x, x.y += N(i) * xi.y;
      J(0, 0) += xi.x * dN(i, 0), J(0, 1) += xi.x * dN(i, 1);
      J(1, 0) += xi.y * dN(i, 0), J(1, 1) += xi.y * dN(i, 1);
    }
    const double radius = ctx.setup.dynamics->axisymmetric ? x.x : 1.0;
    M += N * N.transpose() * (density(ctx, static_cast<int>(e), x) * q.weight * J.determinant() * radius);
  }
  return M;
}

Eigen::MatrixXd on_translations(const Eigen::MatrixXd& A) {
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(2 * A.rows(), 2 * A.cols());
  for (Eigen::Index i = 0; i < A.rows(); ++i)
    for (Eigen::Index j = 0; j < A.cols(); ++j) out(2 * i, 2 * j) = out(2 * i + 1, 2 * j + 1) = A(i, j);
  return out;
}

WaveProperties wave_properties(const PhaseContext& ctx, const std::vector<PointModel>& models, const ElementState& start,
                               std::size_t e) {
  WaveProperties w;
  const auto n = static_cast<double>(start.size());
  for (std::size_t q = 0; q < start.size(); ++q) {
    const Tangent4 D = vibration_tangent(models[q], start[q]);
    w.E_oed += D(1, 1) / n;
    w.G += D(3, 3) / n;
    w.rho += density(ctx, static_cast<int>(e), ctx.geometry[e][q].x) / n;
    const SoilMaterial& m = *ctx.setup.material[e];
    if (has_pressure_field(ctx.phase) && carries_pore_pressure(m))
      w.E_oed += water_stiffness(m, ctx.geometry[e][q].x.y, start[q]) / n;
  }
  return w;
}

void add_dashpots(const PhaseContext& ctx, const std::vector<BoundaryEdge>& edges, int normal,
                  const std::vector<WaveProperties>& waves, Triplets& out) {
  const Mesh& mesh = ctx.mesh;
  const DynamicBoundaries& b = ctx.phase.dynamics.boundaries;
  const TriangleElement& el = triangle_element(mesh.element_type);
  for (const BoundaryEdge& edge : edges) {
    const WaveProperties& w = waves[static_cast<std::size_t>(edge.element)];
    const Point2& x0 = mesh.nodes[static_cast<std::size_t>(edge.nodes.front())];
    const Point2& x1 = mesh.nodes[static_cast<std::size_t>(edge.nodes.back())];
    const double length = std::hypot(x1.x - x0.x, x1.y - x0.y);
    const auto n = static_cast<Eigen::Index>(edge.nodes.size());
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    for (std::size_t g = 0; g < el.edge_abscissa.size(); ++g) {
      const ShapeVector N = edge_shape(el.order, el.edge_abscissa[g]);
      const double r = (1 + el.edge_abscissa[g]) / 2;
      const double radius = ctx.setup.dynamics->axisymmetric ? x0.x + r * (x1.x - x0.x) : 1.0;
      A += N * N.transpose() * (el.edge_weight[g] * length / 2 * radius);
    }
    const double c[2] = {b.c1 * w.rho * w.V_p(), b.c2 * w.rho * w.V_s()};
    for (int k = 0; k < 2; ++k) {
      std::vector<int> dofs;
      for (int node : edge.nodes) dofs.push_back(node_dof(node, k));
      add_triplets(out, dofs, A, k == normal ? c[0] : c[1]);
    }
  }
}

bool dashpots(Side s) { return s == Side::Viscous || s == Side::FreeField; }

}

double WaveProperties::V_p() const { return std::sqrt(E_oed / rho); }
double WaveProperties::V_s() const { return std::sqrt(G / rho); }

double density(const PhaseContext& ctx, int element, const Point2& x) {
  return unit_weight(*ctx.setup.material[static_cast<std::size_t>(element)], ctx.setup.dynamics->water, x, element) / kGravity;
}

BoundaryConditions phase_fixities(const Project& project, const Phase& phase) {
  BoundaryConditions out = project.boundary;
  if (phase.type == Phase::Type::Modal && phase.modal.tied_sides) out.x_min = out.x_max = Fixity::Free;
  if (phase.type != Phase::Type::Dynamic) return out;
  const DynamicBoundaries& b = phase.dynamics.boundaries;
  if (b.x_min != Side::Supported) out.x_min = Fixity::Free;
  if (b.x_max != Side::Supported) out.x_max = Fixity::Free;
  if (b.base != Base::Rigid) out.y_min = Fixity::Free;
  return out;
}

bool sides_tied(const Phase& phase) {
  return (phase.type == Phase::Type::Dynamic && phase.dynamics.boundaries.x_min == Side::Tied) ||
         (phase.type == Phase::Type::Modal && phase.modal.tied_sides);
}

void set_boundary_edges(const Mesh& mesh, const std::vector<bool>& active, double tolerance, DynamicSetup& d) {
  const Box box = bounding_box(mesh);
  const TriangleElement& el = triangle_element(mesh.element_type);
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!active[e]) continue;
    for (int k = 0; k < 3; ++k) {
      BoundaryEdge edge;
      edge.element = static_cast<int>(e);
      for (int local : triangle_edge_nodes(el, k)) edge.nodes.push_back(mesh.elements[e][static_cast<std::size_t>(local)]);
      const auto on = [&](auto coordinate, double side) {
        return std::all_of(edge.nodes.begin(), edge.nodes.end(), [&](int n) {
          return std::fabs(coordinate(mesh.nodes[static_cast<std::size_t>(n)]) - side) <= tolerance;
        });
      };
      const auto x = [](const Point2& p) { return p.x; };
      const auto y = [](const Point2& p) { return p.y; };
      std::vector<BoundaryEdge>* target = on(x, box.x_min)   ? &d.x_min
                                          : on(x, box.x_max) ? &d.x_max
                                          : on(y, box.y_min) ? &d.base
                                                             : nullptr;
      if (!target) continue;
      const Point2& a = mesh.nodes[static_cast<std::size_t>(edge.nodes.front())];
      const Point2& b = mesh.nodes[static_cast<std::size_t>(edge.nodes.back())];
      if (target == &d.base ? b.x < a.x : b.y < a.y) std::reverse(edge.nodes.begin(), edge.nodes.end());
      target->push_back(edge);
    }
  }
  const auto below = [&mesh](const BoundaryEdge& a, const BoundaryEdge& b) {
    return mesh.nodes[static_cast<std::size_t>(a.nodes[0])].y < mesh.nodes[static_cast<std::size_t>(b.nodes[0])].y;
  };
  std::sort(d.x_min.begin(), d.x_min.end(), below);
  std::sort(d.x_max.begin(), d.x_max.end(), below);
}

std::vector<std::array<int, 2>> tied_side_nodes(const Mesh& mesh, const std::vector<bool>& node_active, double tolerance) {
  const Box box = bounding_box(mesh);
  std::vector<int> left, right;
  for (std::size_t n = 0; n < mesh.nodes.size(); ++n) {
    if (!node_active[n]) continue;
    if (std::fabs(mesh.nodes[n].x - box.x_min) <= tolerance) left.push_back(static_cast<int>(n));
    if (std::fabs(mesh.nodes[n].x - box.x_max) <= tolerance) right.push_back(static_cast<int>(n));
  }
  const auto y = [&mesh](int n) { return mesh.nodes[static_cast<std::size_t>(n)].y; };
  const auto lower = [&y](int a, int b) { return y(a) < y(b); };
  std::sort(left.begin(), left.end(), lower);
  std::sort(right.begin(), right.end(), lower);
  const std::string advice =
      "degrés de liberté liés : les nœuds des deux bords latéraux doivent être aux mêmes cotes (mêmes couches et même "
      "taille de maille sur les deux bords)";
  if (left.size() != right.size()) throw Error(advice);
  std::vector<std::array<int, 2>> out;
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (std::fabs(y(left[i]) - y(right[i])) > tolerance) throw Error(advice);
    out.push_back({left[i], right[i]});
  }
  return out;
}

Eigen::VectorXd rigid_translation(const PhaseSetup& s, int component) {
  Eigen::VectorXd r = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  for (std::size_t n = 0; n < s.node_active.size(); ++n)
    if (s.node_active[n]) r(node_dof(static_cast<int>(n), component)) = 1;
  for (const EmbeddedElement& el : s.structures.embedded)
    for (std::size_t i = static_cast<std::size_t>(component); i < el.dofs.size(); i += kNodeDofs) r(el.dofs[i]) = 1;
  return r;
}

DynamicMatrices dynamic_matrices(const PhaseContext& ctx, const State& start) {
  const Mesh& mesh = ctx.mesh;
  const PhaseSetup& s = ctx.setup;
  const DynamicBoundaries& b = ctx.phase.dynamics.boundaries;
  const auto n = static_cast<Eigen::Index>(s.equation.size());
  const std::vector<NaturalPoint> rule = collapsed_rule(triangle_element(mesh.element_type).order + 1);
  const ModelField models = model_field(ctx, 1.0);
  DynamicMatrices out;
  out.waves.resize(mesh.elements.size());
  Triplets mass, damping, base;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!s.active[e]) continue;
    const RayleighDamping& r = s.material[e]->rayleigh;
    const std::vector<int> dofs = element_dofs(mesh.elements[e]);
    const Eigen::MatrixXd Me = on_translations(element_mass(ctx, e, rule));
    add_triplets(mass, dofs, Me, 1);
    add_triplets(damping, dofs, Me, r.alpha);
    if (r.beta > 0) {
      ElementMatrix Ke = ElementMatrix::Zero(Me.rows(), Me.cols());
      for (std::size_t q = 0; q < ctx.geometry[e].size(); ++q) {
        const StressPointGeometry& g = ctx.geometry[e][q];
        Ke += g.B.transpose() * vibration_tangent(models[e][q], start.points[e][q]) * g.B * g.dV;
      }
      add_triplets(damping, dofs, Ke, r.beta);
    }
    out.waves[e] = wave_properties(ctx, models[e], start.points[e], e);
  }
  add_structure_dynamics(
      s.structures, kGravity,
      [&mass](const std::vector<int>& dofs, const Eigen::MatrixXd& A) { add_triplets(mass, dofs, A, 1); },
      [&damping](const std::vector<int>& dofs, const Eigen::MatrixXd& A) { add_triplets(damping, dofs, A, 1); });
  if (dashpots(b.x_min)) add_dashpots(ctx, s.dynamics->x_min, 0, out.waves, damping);
  if (dashpots(b.x_max)) add_dashpots(ctx, s.dynamics->x_max, 0, out.waves, damping);
  if (b.base != Base::Rigid) add_dashpots(ctx, s.dynamics->base, 1, out.waves, base);
  damping.insert(damping.end(), base.begin(), base.end());
  out.M = matrix_of(mass, n) + s.dynamics->added_mass;
  out.C = matrix_of(damping, n);
  out.C_base = matrix_of(base, n);
  return out;
}

StepKinematics::StepKinematics(const TimeIntegration& t, double step)
    : dt(step), beta(t.alpha > 0 ? (1 + t.alpha) * (1 + t.alpha) / 4 : t.beta),
      gamma(t.alpha > 0 ? 0.5 + t.alpha : t.gamma), alpha(t.alpha) {}

Eigen::VectorXd StepKinematics::acceleration(const Eigen::VectorXd& du, const Eigen::VectorXd& v,
                                             const Eigen::VectorXd& a) const {
  return mass_factor() * (du - dt * v) - (1 / (2 * beta) - 1) * a;
}

Eigen::VectorXd StepKinematics::velocity(const Eigen::VectorXd& v, const Eigen::VectorXd& a,
                                         const Eigen::VectorXd& a_new) const {
  return v + dt * ((1 - gamma) * a + gamma * a_new);
}

namespace {

void require_dynamic(bool ok, const std::string& message) {
  if (!ok) throw Error("projet géotechnique : " + message);
}

void validate_signal(const DynamicSignal& s, const std::string& who) {
  try {
    signal_value(s, 0);
  } catch (const Error& e) {
    require_dynamic(false, who + " : " + e.what());
  }
}

void validate_integration(const DynamicControl& c, const std::string& who) {
  require_dynamic(c.duration > 0 && std::isfinite(c.duration), who + " : durée de la phase dynamique <= 0");
  require_dynamic(!c.time_step || (*c.time_step > 0 && *c.time_step <= c.duration),
                  who + " : pas de temps <= 0 ou supérieur à la durée");
  require_dynamic(c.substeps.value_or(1) >= 1, who + " : nombre de sous-pas < 1");
  const TimeIntegration& t = c.integration;
  require_dynamic(t.alpha >= 0 && t.alpha <= 1.0 / 3, who + " : alpha de la méthode HHT hors de [0, 1/3]");
  require_dynamic(t.gamma >= 0.5 && t.beta >= (t.gamma + 0.5) * (t.gamma + 0.5) / 4 * (1 - 1e-12) && std::isfinite(t.beta + t.gamma),
                  who + " : schéma de Newmark non stable (gamma >= 1/2 et beta >= (gamma + 1/2)^2 / 4)");
}

void validate_boundaries(const Project& p, const Phase& ph, const std::string& who) {
  const DynamicBoundaries& b = ph.dynamics.boundaries;
  const BoundaryConditions& fix = p.boundary;
  require_dynamic(b.c1 >= 0 && b.c2 >= 0 && std::isfinite(b.c1 + b.c2), who + " : coefficients de relaxation négatifs");
  require_dynamic((b.x_min == Side::Tied) == (b.x_max == Side::Tied),
                  who + " : les degrés de liberté liés se donnent aux deux bords latéraux");
  if (p.axisymmetric) {
    const auto plain = [](Side s) { return s == Side::Supported || s == Side::Viscous; };
    require_dynamic(plain(b.x_min) && plain(b.x_max),
                    who + " : en axisymétrie, un bord latéral est appuyé ou visqueux (pas de champ libre ni de nœuds liés)");
    require_dynamic(!b.base_x, who + " : en axisymétrie, pas de mouvement horizontal de la base");
  }
  require_dynamic(b.base != Base::Viscous || (!b.base_x && !b.base_y),
                  who + " : une base visqueuse n'a pas de mouvement (base souple : onde incidente ; base rigide : mouvement)");
  if (b.base_x) validate_signal(b.base_x->signal, who + " : mouvement horizontal de la base");
  if (b.base_y) validate_signal(b.base_y->signal, who + " : mouvement vertical de la base");
  if (b.base == Base::Rigid) {
    require_dynamic(!b.base_x || fix.y_min == Fixity::Full,
                    who + " : le mouvement horizontal d'une base rigide demande une base bloquée dans les deux directions");
    require_dynamic(!b.base_y || fix.y_min != Fixity::Free, who + " : le mouvement vertical d'une base rigide demande une base appuyée");
  }
  if (b.base_x) {
    const auto held = [](Side s, Fixity f) { return s == Side::Supported && f != Fixity::Free; };
    require_dynamic(!held(b.x_min, fix.x_min) && !held(b.x_max, fix.x_max),
                    who + " : un mouvement horizontal de la base demande des bords latéraux de champ libre, liés ou visqueux, "
                          "les appuis latéraux ne se déplaçant pas avec elle");
  }
}

}

void validate_dynamic_phase(const Project& p, const Phase& ph, const std::string& who) {
  const DynamicControl& c = ph.dynamics;
  const auto damping = [&who](const RayleighDamping& r) {
    require_dynamic(r.alpha >= 0 && r.beta >= 0 && std::isfinite(r.alpha + r.beta),
                    who + " : coefficient d'amortissement de Rayleigh négatif");
  };
  for (const SoilMaterial& m : p.materials) damping(m.rayleigh);
  for (const PlateMaterial& m : p.structures.plate_materials) damping(m.rayleigh);
  for (const EmbeddedBeamMaterial& m : p.structures.embedded_materials) damping(m.rayleigh);
  validate_integration(c, who);
  validate_boundaries(p, ph, who);
  for (const auto& l : c.line_loads) validate_signal(l.signal, who + " : charge linéique dynamique");
  for (const auto& l : c.point_loads) {
    validate_signal(l.signal, who + " : charge ponctuelle dynamique");
    require_dynamic(l.load.point >= 0 && static_cast<std::size_t>(l.load.point) < p.mesh.point_nodes.size(),
                    who + " : charge ponctuelle dynamique sur un point inexistant");
  }
  for (const LineMotion& m : c.line_motions) {
    validate_signal(m.motion.signal, who + " : mouvement imposé d'une ligne");
    require_dynamic(m.line >= 0 && std::any_of(p.mesh.line_edges.begin(), p.mesh.line_edges.end(),
                                               [&m](const Mesh::LineEdge& e) { return e.line == m.line; }),
                    who + " : mouvement imposé sur une ligne inexistante");
    require_dynamic(std::isfinite(m.direction.x + m.direction.y) && (m.direction.x != 0 || m.direction.y != 0),
                    who + " : direction nulle du mouvement imposé d'une ligne");
  }
  const auto free_field = [&c](Side s) { return s == Side::FreeField && c.consolidation; };
  require_dynamic(!free_field(c.boundaries.x_min) && !free_field(c.boundaries.x_max),
                  who + " : bords de champ libre non programmés avec la consolidation (bords visqueux ou liés)");
  require_dynamic(std::isfinite(c.initial_velocity.x + c.initial_velocity.y), who + " : vitesse initiale non finie");
  require_dynamic(c.output.snapshot_interval >= 0 && std::isfinite(c.output.snapshot_interval),
                  who + " : intervalle des vues négatif");
}

}
