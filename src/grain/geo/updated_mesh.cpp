#include "grain/geo/updated_mesh.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <utility>

#include "grain/geo/mesh_edges.h"

namespace grain::geo {

ElementGeometry moved_element(const Mesh& mesh, std::size_t element, const std::vector<Point2>& position,
                              const ElementGeometry& drawn, bool axisymmetric) {
  std::vector<Point2> x;
  for (int n : mesh.elements[element]) x.push_back(position[static_cast<std::size_t>(n)]);
  ElementGeometry out = triangle_geometry(triangle_element(mesh.element_type), x, axisymmetric);
  for (std::size_t q = 0; q < out.size(); ++q) out[q].x = drawn[q].x;
  return out;
}

double step_rotation(const StrainMatrix& B_mid, const Eigen::Ref<const Eigen::VectorXd>& du) {
  double w = 0;
  for (Eigen::Index a = 0; a < du.size(); a += 2) w += (B_mid(0, a) * du(a + 1) - B_mid(1, a + 1) * du(a)) / 2;
  return 2 * std::atan(w / 2);
}

namespace {

Stress4 turned(const Stress4& t, double angle) {
  const double c = std::cos(angle), s = std::sin(angle);
  return {c * c * t(0) + s * s * t(1) - 2 * s * c * t(3), s * s * t(0) + c * c * t(1) + 2 * s * c * t(3), t(2),
          s * c * (t(0) - t(1)) + (c * c - s * s) * t(3)};
}

}

PointState turned(const PointState& point, double angle) {
  PointState out = point;
  out.sigma = turned(point.sigma, angle);
  out.hardening.small_strain.H = turned(point.hardening.small_strain.H, angle);
  return out;
}

Strain4 turned_strain(const Strain4& strain, double angle) {
  Strain4 out = turned(Stress4(strain(0), strain(1), strain(2), strain(3) / 2), angle);
  out(3) *= 2;
  return out;
}

ElementMatrix initial_stress_stiffness(const StressPointGeometry& at, const Stress4& total, bool axisymmetric) {
  const Eigen::Index dofs = at.B.cols();
  Eigen::Matrix2d S;
  S << total(0), total(3), total(3), total(1);
  Eigen::Matrix<double, 1, Eigen::Dynamic, Eigen::RowMajor, 1, kMaxTriangleDofs> trace(dofs), spin(dofs);
  for (Eigen::Index b = 0; b < dofs; b += 2) {
    trace(b) = at.B(0, b) + at.B(2, b), trace(b + 1) = at.B(1, b + 1);
    spin(b) = -at.B(1, b + 1) / 2, spin(b + 1) = at.B(0, b) / 2;
  }
  const Stress4 turning(-2 * total(3), 2 * total(3), 0, total(0) - total(1));
  ElementMatrix K = at.B.transpose() * (total * trace + turning * spin);
  for (Eigen::Index a = 0; a < dofs; a += 2) {
    const Eigen::Vector2d g_a(at.B(0, a), at.B(1, a + 1));
    for (Eigen::Index b = 0; b < dofs; b += 2) {
      const Eigen::Vector2d g_b(at.B(0, b), at.B(1, b + 1));
      K.block<2, 2>(a, b) -= (S * g_b) * g_a.transpose();
      if (axisymmetric) K(a, b) -= total(2) * at.B(2, a) * at.B(2, b);
    }
  }
  return K * at.dV;
}

Strain4 logarithmic_strain(const Eigen::Matrix2d& F, double hoop_stretch) {
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> b(F * F.transpose());
  const Eigen::Matrix2d e =
      b.eigenvectors() * (0.5 * b.eigenvalues().array().log()).matrix().asDiagonal() * b.eigenvectors().transpose();
  return {e(0, 0), e(1, 1), std::log(hoop_stretch), 2 * e(0, 1)};
}

bool follows_updated_mesh(const SoilMaterial& m) {
  if (m.swelling || m.viscoelasticity) return false;
  switch (m.model) {
    case SoilMaterial::Model::LinearElastic: return !m.anisotropy;
    case SoilMaterial::Model::MohrCoulomb:
    case SoilMaterial::Model::HardeningSoil:
    case SoilMaterial::Model::SoftSoil:
    case SoilMaterial::Model::ModifiedCamClay:
    case SoilMaterial::Model::Casm:
    case SoilMaterial::Model::HoekBrown: return true;
    default: return false;
  }
}

namespace {

bool in(const std::vector<bool>& flags, int i) { return flags[static_cast<std::size_t>(i)]; }

std::vector<bool> on_free_face(const NewSoil& soil) {
  std::vector<bool> out(soil.mesh.nodes.size(), false);
  for (const auto& [edge, count] : active_edges(soil.mesh, soil.active)) {
    const auto held = [&, &nodes = edge.nodes](int k) {
      return std::all_of(nodes.begin(), nodes.end(), [&](int n) { return in(soil.supported, node_dof(n, k)); });
    };
    if (count != 1 || held(0) || held(1)) continue;
    for (int n : edge.nodes) out[static_cast<std::size_t>(n)] = true;
  }
  return out;
}

double& component(Point2& p, int k) { return k == 0 ? p.x : p.y; }

void solve_harmonic(const NewSoil& soil, const std::vector<std::size_t>& elements, const std::vector<bool>& known, int k,
                    std::vector<Point2>& motion) {
  std::vector<int> equation(known.size(), -1);
  int count = 0;
  for (std::size_t e : elements)
    for (int n : soil.mesh.elements[e])
      if (!in(known, n) && equation[static_cast<std::size_t>(n)] < 0) equation[static_cast<std::size_t>(n)] = count++;
  if (count == 0) return;
  std::vector<Eigen::Triplet<double>> t;
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(count);
  for (std::size_t e : elements) {
    const std::vector<int>& nodes = soil.mesh.elements[e];
    for (const StressPointGeometry& g : soil.drawn[e])
      for (std::size_t a = 0; a < nodes.size(); ++a) {
        const int row = equation[static_cast<std::size_t>(nodes[a])];
        if (row < 0) continue;
        for (std::size_t b = 0; b < nodes.size(); ++b) {
          const auto ia = 2 * static_cast<Eigen::Index>(a), ib = 2 * static_cast<Eigen::Index>(b);
          const double v = (g.B(0, ia) * g.B(0, ib) + g.B(1, ia + 1) * g.B(1, ib + 1)) * g.dV;
          const int column = equation[static_cast<std::size_t>(nodes[b])];
          if (column >= 0) t.emplace_back(row, column, v);
          else rhs(row) -= v * component(motion[static_cast<std::size_t>(nodes[b])], k);
        }
      }
  }
  Eigen::SparseMatrix<double> K(count, count);
  K.setFromTriplets(t.begin(), t.end());
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(K);
  if (ldlt.info() != Eigen::Success) return;
  const Eigen::VectorXd m = ldlt.solve(rhs);
  for (std::size_t n = 0; n < equation.size(); ++n)
    if (equation[n] >= 0) component(motion[n], k) = m(equation[n]);
}

}

MeshMotion place_new_soil(const NewSoil& soil, const MeshMotion& before) {
  const Mesh& mesh = soil.mesh;
  const std::size_t nodes = mesh.nodes.size(), elements = mesh.elements.size();
  MeshMotion out = before;
  if (out.empty()) {
    out.node.assign(nodes, Point2{0, 0});
    out.volume.resize(elements);
    for (std::size_t e = 0; e < elements; ++e)
      for (std::size_t q = 0; soil.was_active[e] && q < soil.drawn[e].size(); ++q) out.volume[e].push_back(soil.drawn[e][q].dV);
  }
  std::vector<bool> known = soil.held;
  for (std::size_t e = 0; e < elements; ++e)
    for (int n : mesh.elements[e])
      if (soil.was_active[e]) known[static_cast<std::size_t>(n)] = true;
  for (std::size_t n = 0; n < nodes; ++n)
    if (!known[n]) out.node[n] = {0, 0};
  const std::vector<bool> held = known;
  for (const auto& [a, b] : soil.pairs)
    for (const auto& [from, to] : {std::pair{a, b}, std::pair{b, a}})
      if (in(held, from) && !in(held, to)) {
        out.node[static_cast<std::size_t>(to)] = out.node[static_cast<std::size_t>(from)];
        known[static_cast<std::size_t>(to)] = true;
      }
  const std::vector<bool> free_face = on_free_face(soil);
  std::vector<std::size_t> placed;
  for (std::size_t e = 0; e < elements; ++e)
    if (soil.active[e] && !soil.was_active[e]) placed.push_back(e);
  for (int k = 0; k < 2; ++k) {
    std::vector<bool> fixed = known;
    for (std::size_t n = 0; n < nodes; ++n) fixed[n] = known[n] || free_face[n] || in(soil.supported, node_dof(static_cast<int>(n), k));
    solve_harmonic(soil, placed, fixed, k, out.node);
  }
  const std::vector<Point2> position = moved_nodes(mesh, out);
  for (std::size_t e : placed) {
    out.volume[e].clear();
    for (const StressPointGeometry& g : moved_element(mesh, e, position, soil.drawn[e], soil.axisymmetric)) out.volume[e].push_back(g.dV);
  }
  return out;
}

std::vector<Point2> moved_nodes(const Mesh& mesh, const MeshMotion& motion) {
  std::vector<Point2> x = mesh.nodes;
  for (std::size_t n = 0; n < motion.node.size(); ++n) x[n].x += motion.node[n].x, x[n].y += motion.node[n].y;
  return x;
}

}
