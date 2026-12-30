#include "grain/geo/hydrodynamic_mass.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <set>
#include <utility>

#include "grain/core.h"
#include "grain/geo/dynamic_model.h"
#include "grain/geo/mesh_edges.h"

namespace grain::geo {

namespace {

constexpr double kDegrees = 180 / std::numbers::pi;
constexpr double kWestergaard = 7.0 / 8;
constexpr double kZangarStep = 15;
constexpr std::array<double, 6> kZangarCm = {0.735, 0.63, 0.52, 0.41, 0.295, 0.165};
constexpr double kVertical = 0.01;

constexpr std::array<double, 5> kGaussPoint = {0.1488743389816312, 0.4333953941292472, 0.6794095682990244,
                                               0.8650633666889845, 0.9739065285171717};
constexpr std::array<double, 5> kGaussWeight = {0.2955242247147529, 0.2692667193099963, 0.2190863625159820,
                                                0.1494513491505806, 0.0666713443086881};

void require(bool ok, const std::string& message) {
  if (!ok) throw Error("projet géotechnique : " + message);
}

}

double zangar_coefficient(double theta) {
  const double t = std::clamp(theta, 0.0, kZangarMaxAngle) / kZangarStep;
  const auto i = std::min(static_cast<std::size_t>(t), kZangarCm.size() - 2);
  return kZangarCm[i] + (t - static_cast<double>(i)) * (kZangarCm[i + 1] - kZangarCm[i]);
}

double face_angle(const HydrodynamicMass& h) {
  return std::atan2(std::fabs(h.b.x - h.a.x), std::fabs(h.b.y - h.a.y)) * kDegrees;
}

double added_mass(const HydrodynamicMass& h, double rho_w, double y) {
  if (y < h.y_base || y > h.y_surface) return 0;
  const double H = h.y_surface - h.y_base, X = (h.y_surface - y) / H;
  if (h.formula == HydrodynamicMass::Formula::Westergaard) return kWestergaard * rho_w * H * std::sqrt(X);
  const double theta = face_angle(h), parabola = X * (2 - X);
  return zangar_coefficient(theta) / 2 * (parabola + std::sqrt(parabola)) * rho_w * H / std::cos(theta / kDegrees);
}

Eigen::MatrixXd added_mass_matrix(const HydrodynamicMass& h, double rho_w, const TriangleElement& element,
                                  const Point2& x0, const Point2& x1) {
  const int nodes = element.order + 1;
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(2 * nodes, 2 * nodes);
  const double rise = x1.y - x0.y, length = std::hypot(x1.x - x0.x, rise);
  const double top = std::min(std::max(x0.y, x1.y), h.y_surface), bottom = std::max(std::min(x0.y, x1.y), h.y_base);
  if (!(top > bottom)) return M;
  const double s_top = (top - x0.y) / rise, s_bottom = (bottom - x0.y) / rise;
  const Eigen::Vector2d n(-rise / length, (x1.x - x0.x) / length);
  Eigen::MatrixXd B(2, 2 * nodes);
  for (std::size_t k = 0; k < kGaussPoint.size(); ++k)
    for (const double side : {-1.0, 1.0}) {
      const double r = (1 + side * kGaussPoint[k]) / 2, s = s_top + (s_bottom - s_top) * r * r;
      const double ds = std::fabs(s_bottom - s_top) * 2 * r * length * kGaussWeight[k] / 2;
      const ShapeVector N = edge_shape(element.order, 2 * s - 1);
      for (int i = 0; i < nodes; ++i) B.block<2, 2>(0, 2 * i) = N(i) * Eigen::Matrix2d::Identity();
      const Eigen::VectorXd normal = B.transpose() * n;
      M += normal * normal.transpose() * (added_mass(h, rho_w, x0.y + s * rise) * ds);
    }
  return M;
}

namespace {

double immersed_height(const HydrodynamicMass& h, double y0, double y1) {
  return std::max(0.0, std::min(std::max(y0, y1), h.y_surface) - std::max(std::min(y0, y1), h.y_base));
}

std::pair<int, int> ends(const std::vector<int>& nodes) { return std::minmax(nodes.front(), nodes.back()); }

std::vector<Edge> face_edges(const Project& p, const Phase& construction, const std::vector<bool>& element_active,
                             const LineSupport& face, double tolerance) {
  std::set<int> plate_lines;
  for (std::size_t i = 0; i < p.structures.plates.size() && i < construction.plate_active.size(); ++i)
    if (construction.plate_active[i]) plate_lines.insert(p.structures.plates[i].line);
  std::vector<Edge> out;
  std::set<std::pair<int, int>> covered;
  for (const Mesh::LineEdge& le : p.mesh.line_edges) {
    const Edge edge{le.nodes};
    if (plate_lines.count(le.line) == 0 || !face.contains(p.mesh, edge, tolerance)) continue;
    out.push_back(edge);
    for (const std::vector<int>* side : {&le.nodes, &le.left, &le.right}) covered.insert(ends(*side));
  }
  for (const auto& [edge, count] : active_edges(p.mesh, element_active))
    if (count == 1 && covered.count(ends(edge.nodes)) == 0 && face.contains(p.mesh, edge, tolerance)) out.push_back(edge);
  return out;
}

void validate_face(const HydrodynamicMass& h, const std::string& of) {
  require(std::isfinite(h.a.x + h.a.y + h.b.x + h.b.y + h.y_base + h.y_surface), of + " : valeur non finie");
  require(h.a.y != h.b.y, of + " : parement horizontal ou de longueur nulle");
  require(h.y_surface > h.y_base, of + " : surface libre au-dessous du niveau de base de l'eau");
  require(immersed_height(h, h.a.y, h.b.y) > 0, of + " : parement hors de l'eau");
  const double theta = face_angle(h);
  if (h.formula == HydrodynamicMass::Formula::Westergaard)
    require(theta <= kVertical, of + " : la formule de Westergaard demande un parement vertical (parement incliné : Zangar)");
  else
    require(theta <= kZangarMaxAngle, of + " : parement incliné de plus de 75° sur la verticale, hors des essais de Zangar");
}

}

Eigen::SparseMatrix<double> added_mass(const Project& p, const Phase& phase, const Phase& construction,
                                       const std::vector<bool>& element_active, double tolerance, Eigen::Index dof_count) {
  std::vector<Eigen::Triplet<double>> triplets;
  const TriangleElement& element = triangle_element(p.mesh.element_type);
  for (const HydrodynamicMass& h : phase.added_masses) {
    const LineSupport face(h.a, h.b, 0, "masse d'eau ajoutée");
    double height = 0;
    for (const Edge& edge : face_edges(p, construction, element_active, face, tolerance)) {
      const Point2 &x0 = p.mesh.nodes[static_cast<std::size_t>(edge.a())], &x1 = p.mesh.nodes[static_cast<std::size_t>(edge.b())];
      height += immersed_height(h, x0.y, x1.y);
      const Eigen::MatrixXd M = added_mass_matrix(h, p.gamma_w / kGravity, element, x0, x1);
      const auto dof = [&edge](Eigen::Index i) { return node_dof(edge.nodes[static_cast<std::size_t>(i / 2)], static_cast<int>(i % 2)); };
      for (Eigen::Index i = 0; i < M.rows(); ++i)
        for (Eigen::Index j = 0; j < M.cols(); ++j)
          if (M(i, j) != 0) triplets.emplace_back(dof(i), dof(j), M(i, j));
    }
    require(std::fabs(height - immersed_height(h, h.a.y, h.b.y)) <= 2 * tolerance,
            "masse d'eau ajoutée : la partie immergée du parement n'est pas faite de bords libres du sol ou de plaques actives");
  }
  Eigen::SparseMatrix<double> out(dof_count, dof_count);
  out.setFromTriplets(triplets.begin(), triplets.end());
  return out;
}

void validate_added_masses(const Project& p, const Phase& phase, const std::string& who) {
  if (phase.added_masses.empty()) return;
  const std::string of = who + " : masse d'eau ajoutée";
  require(phase.type == Phase::Type::Dynamic || phase.type == Phase::Type::Modal,
          of + " : phases dynamiques et analyses modales seulement");
  require(!p.axisymmetric, of + " : formules planes, sans objet en axisymétrie");
  for (const HydrodynamicMass& h : phase.added_masses) validate_face(h, of);
}

}
