#include "grain/geo/triangle_element.h"

#include <cmath>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr int kT6Order = 2, kT15Order = 4;

struct Factor {
  double value = 1, derivative = 0, second = 0;
};
Factor lagrange_factor(int order, int a, double L) {
  Factor f;
  for (int b = 0; b < a; ++b) {
    const double term = (order * L - b) / (b + 1);
    const double dterm = static_cast<double>(order) / (b + 1);
    f.second = f.second * term + 2 * f.derivative * dterm;
    f.derivative = f.derivative * term + f.value * dterm;
    f.value *= term;
  }
  return f;
}

std::vector<std::array<int, 3>> node_indices(int order) {
  std::vector<std::array<int, 3>> idx;
  for (int k = 0; k < 3; ++k) {
    std::array<int, 3> a{0, 0, 0};
    a[static_cast<std::size_t>(k)] = order;
    idx.push_back(a);
  }
  for (int k = 0; k < 3; ++k)
    for (int j = 1; j < order; ++j) {
      std::array<int, 3> a{0, 0, 0};
      a[static_cast<std::size_t>(k)] = order - j;
      a[static_cast<std::size_t>((k + 1) % 3)] = j;
      idx.push_back(a);
    }
  for (int a0 = order - 2; a0 >= 1; --a0)
    for (int a1 = order - 1 - a0; a1 >= 1; --a1) idx.push_back({a0, a1, order - a0 - a1});
  return idx;
}

NaturalPoint natural(double L1, double L2, double w) { return {L1, L2, w / 2}; }

void add_orbit3(std::vector<NaturalPoint>& rule, double a, double w) {
  const double b = (1 - a) / 2;
  rule.push_back(natural(b, b, w));
  rule.push_back(natural(a, b, w));
  rule.push_back(natural(b, a, w));
}

void add_orbit6(std::vector<NaturalPoint>& rule, double a, double b, double w) {
  const double c = 1 - a - b;
  const double L[6][3] = {{a, b, c}, {a, c, b}, {b, a, c}, {b, c, a}, {c, a, b}, {c, b, a}};
  for (const auto& l : L) rule.push_back(natural(l[1], l[2], w));
}

std::vector<NaturalPoint> strang_fix_degree2() {
  return {{1.0 / 6, 1.0 / 6, 1.0 / 6}, {2.0 / 3, 1.0 / 6, 1.0 / 6}, {1.0 / 6, 2.0 / 3, 1.0 / 6}};
}

std::vector<NaturalPoint> dunavant_degree6() {
  std::vector<NaturalPoint> rule;
  add_orbit3(rule, 0.501426509658179, 0.116786275726379);
  add_orbit3(rule, 0.873821971016996, 0.050844906370207);
  add_orbit6(rule, 0.053145049844817, 0.310352451033784, 0.082851075618374);
  return rule;
}

TriangleElement make_element(ElementType type) {
  TriangleElement el;
  el.type = type;
  el.order = type == ElementType::T6 ? kT6Order : kT15Order;
  el.node_index = node_indices(el.order);
  el.nodes = static_cast<int>(el.node_index.size());
  el.stress_points = type == ElementType::T6 ? strang_fix_degree2() : dunavant_degree6();
  const GaussRule edge = gauss_legendre(el.order + 1);
  el.edge_abscissa = edge.abscissa;
  el.edge_weight = edge.weight;
  return el;
}

}

const TriangleElement& triangle_element(ElementType type) {
  static const TriangleElement t6 = make_element(ElementType::T6);
  static const TriangleElement t15 = make_element(ElementType::T15);
  return type == ElementType::T6 ? t6 : t15;
}

const TriangleElement& lagrange_triangle(int order) {
  constexpr int kMaxOrder = 4;
  if (order < 1 || order > kMaxOrder) throw Error("triangle de Lagrange : ordre " + std::to_string(order) + " hors de [1, 4]");
  static const std::array<TriangleElement, kMaxOrder> table = [] {
    std::array<TriangleElement, kMaxOrder> t;
    for (int q = 1; q <= kMaxOrder; ++q) {
      TriangleElement& el = t[static_cast<std::size_t>(q - 1)];
      el.order = q;
      el.node_index = node_indices(q);
      el.nodes = static_cast<int>(el.node_index.size());
    }
    return t;
  }();
  return table[static_cast<std::size_t>(order - 1)];
}

void triangle_shape(const TriangleElement& element, double xi, double eta, ShapeVector& N, ShapeGradient& dN) {
  const double L[3] = {1 - xi - eta, xi, eta};
  N.resize(element.nodes);
  dN.resize(element.nodes, 2);
  for (int i = 0; i < element.nodes; ++i) {
    const auto& a = element.node_index[static_cast<std::size_t>(i)];
    Factor f[3];
    for (int k = 0; k < 3; ++k) f[k] = lagrange_factor(element.order, a[static_cast<std::size_t>(k)], L[k]);
    N(i) = f[0].value * f[1].value * f[2].value;
    const double d0 = f[0].derivative * f[1].value * f[2].value;
    const double d1 = f[0].value * f[1].derivative * f[2].value;
    const double d2 = f[0].value * f[1].value * f[2].derivative;
    dN(i, 0) = d1 - d0;
    dN(i, 1) = d2 - d0;
  }
}

void triangle_shape_hessian(const TriangleElement& element, double xi, double eta, ShapeHessian& H) {
  const double L[3] = {1 - xi - eta, xi, eta};
  H.resize(element.nodes, 3);
  for (int i = 0; i < element.nodes; ++i) {
    const auto& a = element.node_index[static_cast<std::size_t>(i)];
    Factor f[3];
    for (int k = 0; k < 3; ++k) f[k] = lagrange_factor(element.order, a[static_cast<std::size_t>(k)], L[k]);
    double d[3][3];
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) {
        double v = 1;
        for (int m = 0; m < 3; ++m) {
          const int order = (m == j) + (m == k);
          v *= order == 0 ? f[m].value : order == 1 ? f[m].derivative : f[m].second;
        }
        d[j][k] = v;
      }
    H(i, 0) = d[1][1] - 2 * d[1][0] + d[0][0];
    H(i, 1) = d[1][2] - d[1][0] - d[2][0] + d[0][0];
    H(i, 2) = d[2][2] - 2 * d[2][0] + d[0][0];
  }
}

std::vector<int> triangle_edge_nodes(const TriangleElement& element, int k) {
  std::vector<int> nodes{k};
  const int per_edge = element.order - 1;
  for (int j = 0; j < per_edge; ++j) nodes.push_back(3 + k * per_edge + j);
  nodes.push_back((k + 1) % 3);
  return nodes;
}

ShapeVector edge_shape(int order, double s) {
  const double La = (1 - s) / 2, Lb = (1 + s) / 2;
  ShapeVector N(order + 1);
  for (int j = 0; j <= order; ++j) N(j) = lagrange_factor(order, order - j, La).value * lagrange_factor(order, j, Lb).value;
  return N;
}

ShapeVector edge_shape_derivative(int order, double s) {
  const double La = (1 - s) / 2, Lb = (1 + s) / 2;
  ShapeVector dN(order + 1);
  for (int j = 0; j <= order; ++j) {
    const Factor fa = lagrange_factor(order, order - j, La), fb = lagrange_factor(order, j, Lb);
    dN(j) = (fa.value * fb.derivative - fa.derivative * fb.value) / 2;
  }
  return dN;
}

GaussRule gauss_legendre(int points) {
  switch (points) {
    case 1: return {{0.0}, {2.0}};
    case 2: {
      const double a = 1 / std::sqrt(3.0);
      return {{-a, a}, {1.0, 1.0}};
    }
    case 3: return {{-std::sqrt(0.6), 0.0, std::sqrt(0.6)}, {5.0 / 9, 8.0 / 9, 5.0 / 9}};
    case 4: {
      const double r = 2 * std::sqrt(6.0 / 5), a1 = std::sqrt((3 - r) / 7), a2 = std::sqrt((3 + r) / 7);
      const double w1 = (18 + std::sqrt(30.0)) / 36, w2 = (18 - std::sqrt(30.0)) / 36;
      return {{-a2, -a1, a1, a2}, {w2, w1, w1, w2}};
    }
    case 5: {
      const double r = 2 * std::sqrt(10.0 / 7), s1 = std::sqrt(5 - r) / 3, s2 = std::sqrt(5 + r) / 3;
      const double w1 = (322 + 13 * std::sqrt(70.0)) / 900, w2 = (322 - 13 * std::sqrt(70.0)) / 900;
      return {{-s2, -s1, 0.0, s1, s2}, {w2, w1, 128.0 / 225, w1, w2}};
    }
    default: throw Error("règle de Gauss-Legendre : 1 à 5 points");
  }
}

std::vector<double> newton_cotes_weights(int order) {
  if (order == 2) return {1.0 / 3, 4.0 / 3, 1.0 / 3};
  if (order == 4) return {7.0 / 45, 32.0 / 45, 12.0 / 45, 32.0 / 45, 7.0 / 45};
  throw Error("règle de Newton-Cotes : ordre 2 ou 4");
}

std::vector<StressPointGeometry> triangle_geometry(const TriangleElement& element, const std::vector<Point2>& nodes,
                                                   bool axisymmetric) {
  const int n = element.nodes;
  Eigen::Matrix<double, Eigen::Dynamic, 2, 0, kMaxTriangleNodes, 2> X(n, 2);
  for (int i = 0; i < n; ++i) {
    X(i, 0) = nodes[static_cast<std::size_t>(i)].x;
    X(i, 1) = nodes[static_cast<std::size_t>(i)].y;
  }
  std::vector<StressPointGeometry> out;
  out.reserve(element.stress_points.size());
  ShapeVector N;
  ShapeGradient dN;
  for (const NaturalPoint& q : element.stress_points) {
    triangle_shape(element, q.xi, q.eta, N, dN);
    const Eigen::Matrix2d J = dN.transpose() * X;
    const double detJ = J.determinant();
    if (!(detJ > 0)) throw Error("élément triangulaire : jacobien négatif ou nul (sommets non orientés ou dégénérés)");
    const ShapeGradient dNx = dN * J.inverse().transpose();
    StressPointGeometry s;
    s.N = N;
    s.dV = q.weight * detJ;
    s.x = {N.dot(X.col(0)), N.dot(X.col(1))};
    s.B = StrainMatrix::Zero(4, 2 * n);
    for (int i = 0; i < n; ++i) {
      s.B(0, 2 * i) = dNx(i, 0);
      s.B(1, 2 * i + 1) = dNx(i, 1);
      s.B(3, 2 * i) = dNx(i, 1);
      s.B(3, 2 * i + 1) = dNx(i, 0);
    }
    if (axisymmetric) {
      const double r = s.x.x;
      if (!(r > 0)) throw Error("élément axisymétrique : point de contrainte sur l'axe ou de rayon négatif");
      for (int i = 0; i < n; ++i) s.B(2, 2 * i) = N(i) / r;
      s.dV *= r;
    }
    out.push_back(std::move(s));
  }
  return out;
}

Point2 edge_point(const std::vector<Point2>& nodes, const ShapeVector& N) {
  Point2 x{0, 0};
  for (std::size_t j = 0; j < nodes.size(); ++j)
    x.x += N(static_cast<Eigen::Index>(j)) * nodes[j].x, x.y += N(static_cast<Eigen::Index>(j)) * nodes[j].y;
  return x;
}

std::vector<std::array<double, 2>> edge_forces(const TriangleElement& element, const Point2& a, const Point2& b,
                                               const Traction& traction, bool axisymmetric) {
  std::vector<Point2> nodes;
  for (int j = 0; j <= element.order; ++j) {
    const double t = static_cast<double>(j) / element.order;
    nodes.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
  }
  const EdgeTraction at_point = [&traction](const Point2& x, const Point2&) { return traction(x); };
  return edge_forces(element, nodes, at_point, axisymmetric);
}

std::vector<std::array<double, 2>> edge_forces(const TriangleElement& element, const std::vector<Point2>& nodes,
                                               const EdgeTraction& traction, bool axisymmetric) {
  const MaterialEdgeTraction of_shape = [&](const ShapeVector& N, const Point2& tangent) {
    return traction(edge_point(nodes, N), tangent);
  };
  return edge_forces(element, nodes, of_shape, axisymmetric);
}

std::vector<std::array<double, 2>> edge_forces(const TriangleElement& element, const std::vector<Point2>& nodes,
                                               const MaterialEdgeTraction& traction, bool axisymmetric) {
  std::vector<std::array<double, 2>> f(static_cast<std::size_t>(element.order + 1), {0.0, 0.0});
  for (std::size_t g = 0; g < element.edge_abscissa.size(); ++g) {
    const double s = element.edge_abscissa[g];
    const ShapeVector N = edge_shape(element.order, s);
    const ShapeVector dN = edge_shape_derivative(element.order, s);
    const Point2 dx = edge_point(nodes, dN);
    const double jacobian = std::hypot(dx.x, dx.y);
    const double w_line = element.edge_weight[g] * jacobian;
    const double w = axisymmetric ? w_line * edge_point(nodes, N).x : w_line;
    const std::array<double, 2> t = traction(N, {dx.x / jacobian, dx.y / jacobian});
    for (int j = 0; j <= element.order; ++j)
      for (std::size_t k = 0; k < 2; ++k) f[static_cast<std::size_t>(j)][k] += w * N(j) * t[k];
  }
  return f;
}

}
