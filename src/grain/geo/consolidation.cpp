#include "grain/geo/consolidation.h"

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

#include "grain/core.h"
#include "grain/geo/permeability.h"
#include "grain/geo/structure_model.h"

namespace grain::geo {

namespace {

constexpr double kCriticalStepEtaT6 = 40;
constexpr double kCriticalStepEtaT15 = 80;

using EdgeKey = std::pair<int, int>;

bool porous(const PressureFieldInput& in, std::size_t e) {
  return in.active[e] && carries_pore_pressure(*in.material[e]);
}

EdgeKey edge_key(int a, int b) { return std::minmax(a, b); }

std::vector<int> tied_representative(const Mesh& mesh, const std::vector<std::array<int, 2>>& ties) {
  std::vector<int> r(mesh.nodes.size());
  for (std::size_t i = 0; i < r.size(); ++i) r[i] = static_cast<int>(i);
  const auto root = [&r](int i) {
    while (r[static_cast<std::size_t>(i)] != i) i = r[static_cast<std::size_t>(i)];
    return i;
  };
  for (const auto& t : ties) {
    const int a = root(t[0]), b = root(t[1]);
    if (a != b) r[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
  }
  for (std::size_t i = 0; i < r.size(); ++i) r[i] = root(static_cast<int>(i));
  return r;
}

std::array<int, 3> corners(const PressureFieldInput& in, const std::vector<int>& tied, std::size_t e) {
  const auto& n = in.mesh.elements[e];
  return {tied[static_cast<std::size_t>(n[0])], tied[static_cast<std::size_t>(n[1])], tied[static_cast<std::size_t>(n[2])]};
}

std::vector<int> element_pressure_nodes(const PressureFieldInput& in, const std::vector<int>& tied, std::size_t e,
                                        const TriangleElement& p_el, std::map<int, int>& corner,
                                        std::map<std::tuple<int, int, int>, int>& edge, PressureField& f) {
  const std::array<int, 3> c = corners(in, tied, e);
  std::vector<int> out;
  for (const auto& a : p_el.node_index) {
    int nonzero = 0, first = -1, second = -1;
    for (int k = 0; k < 3; ++k)
      if (a[static_cast<std::size_t>(k)] > 0) (nonzero++ == 0 ? first : second) = k;
    int id = -1;
    if (nonzero == 1) {
      auto [it, fresh] = corner.try_emplace(c[first], f.nodes);
      id = it->second;
    } else if (nonzero == 2) {
      const int lo = std::min(c[first], c[second]), hi = std::max(c[first], c[second]);
      const int steps = a[static_cast<std::size_t>(c[first] == hi ? first : second)];
      auto [it, fresh] = edge.try_emplace({lo, hi, steps}, f.nodes);
      id = it->second;
    } else {
      id = f.nodes;
    }
    if (id == f.nodes) {
      Point2 x{0, 0};
      for (int k = 0; k < 3; ++k) {
        const Point2& xk = in.mesh.nodes[static_cast<std::size_t>(c[static_cast<std::size_t>(k)])];
        const double L = static_cast<double>(a[static_cast<std::size_t>(k)]) / p_el.order;
        x.x += L * xk.x, x.y += L * xk.y;
      }
      f.position.push_back(x);
      ++f.nodes;
    }
    out.push_back(id);
  }
  return out;
}

void shape_at_points(const PressureFieldInput& in, std::size_t e, const TriangleElement& p_el, PressureField& f) {
  const TriangleElement& u_el = triangle_element(in.mesh.element_type);
  const auto& n = in.mesh.elements[e];
  for (const NaturalPoint& q : u_el.stress_points) {
    ShapeVector Nu, Np;
    ShapeGradient dNu, dNp;
    triangle_shape(u_el, q.xi, q.eta, Nu, dNu);
    triangle_shape(p_el, q.xi, q.eta, Np, dNp);
    Eigen::Matrix2d J = Eigen::Matrix2d::Zero();
    for (std::size_t i = 0; i < n.size(); ++i) {
      const Point2& x = in.mesh.nodes[static_cast<std::size_t>(n[i])];
      const auto ii = static_cast<Eigen::Index>(i);
      J(0, 0) += x.x * dNu(ii, 0), J(0, 1) += x.x * dNu(ii, 1);
      J(1, 0) += x.y * dNu(ii, 0), J(1, 1) += x.y * dNu(ii, 1);
    }
    f.N[e].push_back(Np);
    f.grad[e].push_back(J.transpose().inverse() * dNp.transpose());
  }
}

bool on_closed_side(const PressureFieldInput& in, const Point2& a, const Point2& b, const std::array<double, 4>& box) {
  const ConsolidationControl& c = in.control;
  const double t = in.tolerance;
  const auto both = [&](double va, double vb, double side) { return std::fabs(va - side) <= t && std::fabs(vb - side) <= t; };
  return (c.closed_x_min && both(a.x, b.x, box[0])) || (c.closed_x_max && both(a.x, b.x, box[1])) ||
         (c.closed_y_min && both(a.y, b.y, box[2])) || (c.closed_y_max && both(a.y, b.y, box[3]));
}

std::vector<bool> drained_nodes(const PressureFieldInput& in, const std::vector<int>& tied, const TriangleElement& p_el,
                                const PressureField& f) {
  const Mesh& mesh = in.mesh;
  std::array<double, 4> box{mesh.nodes[0].x, mesh.nodes[0].x, mesh.nodes[0].y, mesh.nodes[0].y};
  for (const Point2& x : mesh.nodes)
    box = {std::min(box[0], x.x), std::max(box[1], x.x), std::min(box[2], x.y), std::max(box[3], x.y)};
  std::map<EdgeKey, int> count;
  std::set<EdgeKey> non_porous;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!in.active[e]) continue;
    const std::array<int, 3> n = corners(in, tied, e);
    for (int k = 0; k < 3; ++k) {
      const EdgeKey key = edge_key(n[static_cast<std::size_t>(k)], n[static_cast<std::size_t>((k + 1) % 3)]);
      if (porous(in, e)) ++count[key];
      else non_porous.insert(key);
    }
  }
  std::vector<bool> drained(static_cast<std::size_t>(f.nodes), false);
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!porous(in, e)) continue;
    const auto& raw = mesh.elements[e];
    const std::array<int, 3> n = corners(in, tied, e);
    for (int k = 0; k < 3; ++k) {
      const int a = n[static_cast<std::size_t>(k)], b = n[static_cast<std::size_t>((k + 1) % 3)];
      const EdgeKey key = edge_key(a, b);
      const EdgeKey face = edge_key(raw[static_cast<std::size_t>(k)], raw[static_cast<std::size_t>((k + 1) % 3)]);
      if (count[key] != 1 || non_porous.count(key) > 0 || in.closed_faces.count(face) > 0) continue;
      if (on_closed_side(in, mesh.nodes[static_cast<std::size_t>(a)], mesh.nodes[static_cast<std::size_t>(b)], box)) continue;
      for (int local : triangle_edge_nodes(p_el, k))
        drained[static_cast<std::size_t>(f.element_nodes[e][static_cast<std::size_t>(local)])] = true;
    }
  }
  return drained;
}

int unknown(const PressureField& f, std::size_t e, std::size_t j) {
  return f.equation[static_cast<std::size_t>(f.element_nodes[e][j])];
}

Eigen::RowVectorXd volumetric_row(const StrainMatrix& B) { return B.row(0) + B.row(1) + B.row(2); }

double weight(const PointWeights& w, std::size_t e, std::size_t qi) { return w.empty() ? 1.0 : w[e][qi]; }

}

PressureField pressure_field(const PressureFieldInput& in) {
  const Mesh& mesh = in.mesh;
  PressureField f;
  f.order = triangle_element(mesh.element_type).order - 1;
  f.gamma_w = in.gamma_w;
  const TriangleElement& p_el = lagrange_triangle(f.order);
  const std::size_t ne = mesh.elements.size();
  f.element_nodes.resize(ne);
  f.N.resize(ne);
  f.grad.resize(ne);
  std::map<int, int> corner;
  std::map<std::tuple<int, int, int>, int> edge;
  const std::vector<int> tied = tied_representative(mesh, in.ties);
  for (std::size_t e = 0; e < ne; ++e) {
    if (!porous(in, e)) continue;
    f.element_nodes[e] = element_pressure_nodes(in, tied, e, p_el, corner, edge, f);
    shape_at_points(in, e, p_el, f);
  }
  const std::vector<bool> drained = drained_nodes(in, tied, p_el, f);
  f.equation.assign(static_cast<std::size_t>(f.nodes), -1);
  for (int i = 0; i < f.nodes; ++i)
    if (!drained[static_cast<std::size_t>(i)]) f.equation[static_cast<std::size_t>(i)] = f.free_count++;
  return f;
}

PointWeights water_compressibility(const PressureField& f, const PressureFieldInput& in,
                                   const std::vector<std::vector<PointState>>& start) {
  PointWeights c(f.element_nodes.size());
  for (std::size_t e = 0; e < c.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    for (std::size_t qi = 0; qi < in.geometry[e].size(); ++qi)
      c[e].push_back(1 / water_stiffness(*in.material[e], in.geometry[e][qi].x.y, start[e][qi]));
  }
  return c;
}

namespace {

template <class At>
Eigen::SparseMatrix<double> pressure_matrix(const PressureField& f, const At& at) {
  std::vector<Eigen::Triplet<double>> t;
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e)
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      const Eigen::MatrixXd M = at(e, qi);
      for (std::size_t j = 0; j < f.element_nodes[e].size(); ++j) {
        const int pj = unknown(f, e, j);
        if (pj < 0) continue;
        for (std::size_t l = 0; l < f.element_nodes[e].size(); ++l)
          if (const int pl = unknown(f, e, l); pl >= 0)
            t.emplace_back(pj, pl, M(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(l)));
      }
    }
  Eigen::SparseMatrix<double> A(f.free_count, f.free_count);
  A.setFromTriplets(t.begin(), t.end());
  return A;
}

}

Eigen::SparseMatrix<double> permeability_matrix(const PressureField& f, const PressureFieldInput& in,
                                                const PointWeights& ratio) {
  return pressure_matrix(f, [&](std::size_t e, std::size_t qi) -> Eigen::MatrixXd {
    const SoilMaterial& m = *in.material[e];
    const Eigen::Matrix2d K = weight(ratio, e, qi) * Eigen::Vector2d(m.k_x, m.k_y).asDiagonal().toDenseMatrix();
    const auto& G = f.grad[e][qi];
    return G.transpose() * (K / f.gamma_w) * G * in.geometry[e][qi].dV;
  });
}

CoupledMatrices coupled_matrices(const PressureField& f, const PressureFieldInput& in, const std::vector<int>& equation,
                                 int free_displacements, const PointWeights& compressibility) {
  CoupledMatrices out;
  out.Q = coupling_matrix(f, in, equation, free_displacements, f.equation, f.free_count, PointWeights{});
  out.S = pressure_matrix(f, [&](std::size_t e, std::size_t qi) -> Eigen::MatrixXd {
    const Eigen::VectorXd& N = f.N[e][qi];
    return N * N.transpose() * (in.geometry[e][qi].dV * compressibility[e][qi]);
  });
  out.H = permeability_matrix(f, in, {});
  return out;
}

void free_all_nodes(PressureField& f) {
  f.equation.resize(static_cast<std::size_t>(f.nodes));
  for (int i = 0; i < f.nodes; ++i) f.equation[static_cast<std::size_t>(i)] = i;
  f.free_count = f.nodes;
}

Eigen::SparseMatrix<double> coupling_matrix(const PressureField& f, const PressureFieldInput& in,
                                            const std::vector<int>& equation, int rows, const std::vector<int>& column,
                                            int columns, const PressureRow& row) {
  std::vector<Eigen::Triplet<double>> q;
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    const auto& nodes = in.mesh.elements[e];
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      const Eigen::RowVectorXd r = row(e, qi);
      if (r.size() == 0) continue;
      const StressPointGeometry& g = in.geometry[e][qi];
      const Eigen::RowVectorXd mB = volumetric_row(g.B) * g.dV;
      for (std::size_t j = 0; j < f.element_nodes[e].size(); ++j) {
        const int pj = column[static_cast<std::size_t>(f.element_nodes[e][j])];
        if (pj < 0) continue;
        const double rj = r(static_cast<Eigen::Index>(j));
        for (std::size_t i = 0; i < nodes.size(); ++i)
          for (int k = 0; k < 2; ++k) {
            const int ri = equation[static_cast<std::size_t>(node_dof(nodes[i], k))];
            if (ri >= 0) q.emplace_back(ri, pj, mB(static_cast<Eigen::Index>(2 * i) + k) * rj);
          }
      }
    }
  }
  Eigen::SparseMatrix<double> Q(rows, columns);
  Q.setFromTriplets(q.begin(), q.end());
  return Q;
}

Eigen::SparseMatrix<double> coupling_matrix(const PressureField& f, const PressureFieldInput& in,
                                            const std::vector<int>& equation, int rows, const std::vector<int>& column,
                                            int columns, const PointWeights& w) {
  return coupling_matrix(f, in, equation, rows, column, columns, [&](std::size_t e, std::size_t qi) {
    return Eigen::RowVectorXd(weight(w, e, qi) * f.N[e][qi].transpose());
  });
}

Eigen::VectorXd volumetric_change(const PressureField& f, const PressureFieldInput& in, const Eigen::VectorXd& du,
                                  const PointWeights& w) {
  Eigen::VectorXd out = Eigen::VectorXd::Zero(f.free_count);
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    const auto& nodes = in.mesh.elements[e];
    Eigen::VectorXd ue(2 * static_cast<Eigen::Index>(nodes.size()));
    for (std::size_t i = 0; i < nodes.size(); ++i)
      for (int k = 0; k < 2; ++k) ue(2 * static_cast<Eigen::Index>(i) + k) = du(node_dof(nodes[i], k));
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      const StressPointGeometry& g = in.geometry[e][qi];
      const double ev = volumetric_row(g.B).dot(ue) * g.dV * weight(w, e, qi);
      for (std::size_t j = 0; j < f.element_nodes[e].size(); ++j) {
        const int pj = unknown(f, e, j);
        if (pj >= 0) out(pj) += f.N[e][qi](static_cast<Eigen::Index>(j)) * ev;
      }
    }
  }
  return out;
}

Eigen::VectorXd nodal_volume(const PressureField& f, const PressureFieldInput& in, const PointWeights& d) {
  Eigen::VectorXd out = Eigen::VectorXd::Zero(f.nodes);
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e)
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi)
      for (std::size_t j = 0; j < f.element_nodes[e].size(); ++j)
        out(f.element_nodes[e][j]) += f.N[e][qi](static_cast<Eigen::Index>(j)) * d[e][qi] * in.geometry[e][qi].dV;
  return out;
}

void set_point_pressures(const PressureField& f, const Eigen::VectorXd& p, std::vector<std::vector<PointState>>& points) {
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      double v = 0;
      for (std::size_t j = 0; j < f.element_nodes[e].size(); ++j) {
        const int pj = unknown(f, e, j);
        if (pj >= 0) v += f.N[e][qi](static_cast<Eigen::Index>(j)) * p(pj);
      }
      points[e][qi].p_excess = v;
    }
  }
}

Eigen::VectorXd project_pressures(const PressureField& f, const PressureFieldInput& in,
                                  const std::vector<std::vector<PointState>>& points) {
  if (f.free_count == 0) return Eigen::VectorXd(0);
  std::vector<Eigen::Triplet<double>> m;
  Eigen::VectorXd b = Eigen::VectorXd::Zero(f.free_count);
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      const double dV = in.geometry[e][qi].dV;
      const Eigen::VectorXd& N = f.N[e][qi];
      for (std::size_t j = 0; j < f.element_nodes[e].size(); ++j) {
        const int pj = unknown(f, e, j);
        if (pj < 0) continue;
        b(pj) += N(static_cast<Eigen::Index>(j)) * points[e][qi].p_excess * dV;
        for (std::size_t l = 0; l < f.element_nodes[e].size(); ++l) {
          const int pl = unknown(f, e, l);
          if (pl >= 0) m.emplace_back(pj, pl, N(static_cast<Eigen::Index>(j)) * N(static_cast<Eigen::Index>(l)) * dV);
        }
      }
    }
  }
  Eigen::SparseMatrix<double> M(f.free_count, f.free_count);
  M.setFromTriplets(m.begin(), m.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(M);
  if (ldlt.info() != Eigen::Success) throw Error("consolidation : projection des surpressions impossible (matrice de masse singulière)");
  return ldlt.solve(b);
}

namespace {

ShapeVector shape_at_node(const TriangleElement& from, const TriangleElement& at, std::size_t j) {
  const auto& a = at.node_index[j];
  ShapeVector N;
  ShapeGradient dN;
  triangle_shape(from, static_cast<double>(a[1]) / at.order, static_cast<double>(a[2]) / at.order, N, dN);
  return N;
}

}

std::vector<double> mesh_to_pressure_nodes(const PressureField& f, const Mesh& mesh, const std::vector<double>& nodal) {
  if (nodal.size() != mesh.nodes.size()) throw Error("transfert de pression : une valeur par nœud du maillage");
  const TriangleElement& u_el = triangle_element(mesh.element_type);
  const TriangleElement& p_el = lagrange_triangle(f.order);
  std::vector<double> out(static_cast<std::size_t>(f.nodes), 0.0);
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    const auto& pn = f.element_nodes[e];
    for (std::size_t j = 0; j < pn.size(); ++j) {
      const ShapeVector N = shape_at_node(u_el, p_el, j);
      double v = 0;
      for (std::size_t i = 0; i < mesh.elements[e].size(); ++i)
        v += N(static_cast<Eigen::Index>(i)) * nodal[static_cast<std::size_t>(mesh.elements[e][i])];
      out[static_cast<std::size_t>(pn[j])] = v;
    }
  }
  return out;
}

std::vector<double> pressure_to_mesh_nodes(const PressureField& f, const Mesh& mesh, const std::vector<double>& p) {
  if (p.size() != static_cast<std::size_t>(f.nodes)) throw Error("transfert de pression : une valeur par nœud de pression");
  const TriangleElement& u_el = triangle_element(mesh.element_type);
  const TriangleElement& p_el = lagrange_triangle(f.order);
  std::vector<double> out(mesh.nodes.size(), 0.0);
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    const auto& pn = f.element_nodes[e];
    if (pn.empty()) continue;
    for (std::size_t i = 0; i < mesh.elements[e].size(); ++i) {
      const ShapeVector N = shape_at_node(p_el, u_el, i);
      double v = 0;
      for (std::size_t j = 0; j < pn.size(); ++j) v += N(static_cast<Eigen::Index>(j)) * p[static_cast<std::size_t>(pn[j])];
      out[static_cast<std::size_t>(mesh.elements[e][i])] = v;
    }
  }
  return out;
}

double element_height(const Mesh& mesh, std::size_t element) {
  const std::vector<int>& n = mesh.elements[element];
  const Point2 &a = mesh.nodes[static_cast<std::size_t>(n[0])], &b = mesh.nodes[static_cast<std::size_t>(n[1])],
               &c = mesh.nodes[static_cast<std::size_t>(n[2])];
  return std::sqrt(std::fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)));
}

double diffusion_time_step(ElementType type, double height, double c) {
  return height * height / ((type == ElementType::T6 ? kCriticalStepEtaT6 : kCriticalStepEtaT15) * c);
}

double critical_time_step(const PressureField& f, const PressureFieldInput& in,
                          const std::vector<std::vector<PointState>>& start) {
  const Mesh& mesh = in.mesh;
  int cluster = -1;
  double k_max = 0;
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    const double k = std::max(in.material[e]->k_x, in.material[e]->k_y);
    if (k > k_max) k_max = k, cluster = mesh.element_cluster[e];
  }
  if (cluster < 0) return 0;
  double E = 0, size = 0, nu = 0, ratio = 0;
  int points = 0, elements = 0;
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    if (f.element_nodes[e].empty() || mesh.element_cluster[e] != cluster) continue;
    size += element_height(mesh, e);
    ++elements;
    nu = skeleton_poisson(*in.material[e]);
    for (std::size_t qi = 0; qi < in.geometry[e].size(); ++qi, ++points) {
      E += skeleton_modulus(*in.material[e], in.geometry[e][qi].x.y, start[e][qi]);
      ratio += permeability_ratio(*in.material[e], start[e][qi].volumetric_strain);
    }
  }
  E /= points;
  k_max *= ratio / points;
  size /= elements;
  const double E_oed = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu));
  return diffusion_time_step(mesh.element_type, size, k_max * E_oed / f.gamma_w);
}

namespace {

double max_diagonal(const Eigen::SparseMatrix<double>& A) {
  double m = 0;
  for (Eigen::Index k = 0; k < A.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(A, k); it; ++it)
      if (it.row() == it.col()) m = std::max(m, std::fabs(it.value()));
  return m;
}

}

double pressure_scaling(const Eigen::SparseMatrix<double>& K, const Eigen::SparseMatrix<double>& A) {
  const double d = max_diagonal(A);
  return d > 0 ? std::sqrt(max_diagonal(K) / d) : 1.0;
}

Eigen::SparseMatrix<double> coupled_matrix(const Eigen::SparseMatrix<double>& K, const Eigen::SparseMatrix<double>& Q_u,
                                           const Eigen::SparseMatrix<double>& Q_p, const Eigen::SparseMatrix<double>& A,
                                           double a) {
  const Eigen::Index nu = K.rows(), np = A.rows();
  std::vector<Eigen::Triplet<double>> t;
  t.reserve(static_cast<std::size_t>(K.nonZeros() + Q_u.nonZeros() + Q_p.nonZeros() + A.nonZeros()));
  for (Eigen::Index k = 0; k < K.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(K, k); it; ++it) t.emplace_back(it.row(), it.col(), it.value());
  for (Eigen::Index k = 0; k < Q_u.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(Q_u, k); it; ++it)
      t.emplace_back(it.row(), nu + it.col(), -a * it.value());
  for (Eigen::Index k = 0; k < Q_p.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(Q_p, k); it; ++it)
      t.emplace_back(nu + it.col(), it.row(), -a * it.value());
  for (Eigen::Index k = 0; k < A.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(A, k); it; ++it)
      t.emplace_back(nu + it.row(), nu + it.col(), -a * a * it.value());
  Eigen::SparseMatrix<double> M(nu + np, nu + np);
  M.setFromTriplets(t.begin(), t.end());
  return M;
}

}
