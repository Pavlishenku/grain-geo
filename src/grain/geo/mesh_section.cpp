#include "grain/geo/mesh_section.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "grain/core.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

namespace {

constexpr double kRelativeTolerance = 1e-9;
constexpr int kNewtonIterations = 20;

const Point2& node_at(const Mesh& mesh, int n) { return mesh.nodes[static_cast<std::size_t>(n)]; }

struct Line {
  Point2 a, t;
  double length = 0;
  double along(const Point2& p) const { return (p.x - a.x) * t.x + (p.y - a.y) * t.y; }
  double left(const Point2& p) const { return (p.y - a.y) * t.x - (p.x - a.x) * t.y; }
};

Line line_of(const Point2& a, const Point2& b) {
  const double length = std::hypot(b.x - a.x, b.y - a.y);
  if (!(length > 0) || !std::isfinite(length)) throw Error("coupe : deux points distincts attendus");
  return {a, {(b.x - a.x) / length, (b.y - a.y) / length}, length};
}

double crossing(const Line& line, const std::vector<Point2>& side, double u) {
  const int order = static_cast<int>(side.size()) - 1;
  Point2 x;
  for (int it = 0; it < kNewtonIterations; ++it) {
    const ShapeVector N = edge_shape(order, u), dN = edge_shape_derivative(order, u);
    Point2 dx;
    x = {};
    for (std::size_t j = 0; j < side.size(); ++j) {
      const auto k = static_cast<Eigen::Index>(j);
      x.x += N(k) * side[j].x, x.y += N(k) * side[j].y, dx.x += dN(k) * side[j].x, dx.y += dN(k) * side[j].y;
    }
    const double slope = dx.y * line.t.x - dx.x * line.t.y, left = line.left(x);
    if (std::abs(left) <= kRelativeTolerance * 1e-3 * line.length || slope == 0) break;
    u = std::clamp(u - left / slope, -1.0, 1.0);
  }
  return line.along(x);
}

struct Chord {
  int element = -1;
  double start = 0, end = 0;
  bool on_right_side = false;
};

bool chord_of(const Mesh& mesh, const Line& line, int element, Chord& out) {
  const TriangleElement& el = triangle_element(mesh.element_type);
  const auto& nodes = mesh.elements[static_cast<std::size_t>(element)];
  const double tol = kRelativeTolerance * line.length;
  std::array<double, 3> left{};
  for (std::size_t c = 0; c < 3; ++c) left[c] = line.left(node_at(mesh, nodes[c]));
  std::vector<double> at;
  int on_line = 0;
  for (std::size_t c = 0; c < 3; ++c)
    if (std::abs(left[c]) <= tol) at.push_back(line.along(node_at(mesh, nodes[c]))), ++on_line;
  for (std::size_t k = 0; k < 3; ++k) {
    const double l0 = left[k], l1 = left[(k + 1) % 3];
    if (std::min(std::abs(l0), std::abs(l1)) <= tol || (l0 > 0) == (l1 > 0)) continue;
    std::vector<Point2> side;
    for (int local : triangle_edge_nodes(el, static_cast<int>(k)))
      side.push_back(node_at(mesh, nodes[static_cast<std::size_t>(local)]));
    at.push_back(crossing(line, side, 2 * l0 / (l0 - l1) - 1));
  }
  if (at.size() < 2) return false;
  const auto [low, high] = std::minmax_element(at.begin(), at.end());
  out = {element, std::max(0.0, *low), std::min(line.length, *high), false};
  if (out.end - out.start <= tol) return false;
  out.on_right_side = on_line == 2 && std::min({left[0], left[1], left[2]}) < -tol;
  return true;
}

}

double MeshSection::length() const { return std::hypot(b.x - a.x, b.y - a.y); }

Point2 MeshSection::at(double s) const {
  const double f = s / length();
  return {a.x + f * (b.x - a.x), a.y + f * (b.y - a.y)};
}

MeshSection mesh_section(const Mesh& mesh, const Point2& a, const Point2& b, const std::vector<bool>& active) {
  const Line line = line_of(a, b);
  std::vector<Chord> chords;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    Chord c;
    if ((active.empty() || active[e]) && chord_of(mesh, line, static_cast<int>(e), c)) chords.push_back(c);
  }
  std::sort(chords.begin(), chords.end(), [](const Chord& p, const Chord& q) {
    return p.on_right_side != q.on_right_side ? !p.on_right_side : p.start < q.start;
  });
  MeshSection out{a, b, {}};
  const double tol = kRelativeTolerance * line.length;
  for (const Chord& c : chords) {
    const double middle = (c.start + c.end) / 2;
    const bool read = c.on_right_side && std::any_of(out.pieces.begin(), out.pieces.end(), [&](const auto& p) {
                        return p.start - tol < middle && middle < p.end + tol;
                      });
    if (!read) out.pieces.push_back({c.element, c.start, c.end});
  }
  std::sort(out.pieces.begin(), out.pieces.end(), [](const auto& p, const auto& q) { return p.start < q.start; });
  for (std::size_t k = 1; k < out.pieces.size(); ++k)
    if (std::abs(out.pieces[k].start - out.pieces[k - 1].end) <= tol) out.pieces[k].start = out.pieces[k - 1].end;
  return out;
}

std::vector<SectionPoint> section_points(const Mesh& mesh, const MeshSection& section) {
  const int order = triangle_element(mesh.element_type).order;
  std::vector<SectionPoint> out;
  for (std::size_t k = 0; k < section.pieces.size(); ++k) {
    const MeshSection::Piece& p = section.pieces[k];
    for (int j = 0; j <= order; ++j) {
      const double s = p.start + (p.end - p.start) * j / order;
      out.push_back({s, static_cast<int>(k), natural_point(mesh, p.element, section.at(s))});
    }
  }
  return out;
}

ShapeVector shape_at(const Mesh& mesh, const MeshPoint& p) {
  ShapeVector N;
  ShapeGradient dN;
  triangle_shape(triangle_element(mesh.element_type), p.xi, p.eta, N, dN);
  return N;
}

namespace {

template <class Value>
double weighted(const Mesh& mesh, const MeshPoint& p, const Value& value) {
  const ShapeVector N = shape_at(mesh, p);
  double v = 0;
  for (Eigen::Index i = 0; i < N.size(); ++i) v += N(i) * value(static_cast<std::size_t>(i));
  return v;
}

}

double field_at(const Mesh& mesh, const ElementNodeValues& values, const MeshPoint& p) {
  const auto& of = values[static_cast<std::size_t>(p.element)];
  if (of.empty()) return std::numeric_limits<double>::quiet_NaN();
  return weighted(mesh, p, [&](std::size_t i) { return of[i]; });
}

double field_at(const Mesh& mesh, const std::vector<double>& nodal, const MeshPoint& p) {
  const auto& nodes = mesh.elements[static_cast<std::size_t>(p.element)];
  return weighted(mesh, p, [&](std::size_t i) { return nodal[static_cast<std::size_t>(nodes[i])]; });
}

SectionForces section_forces(const Mesh& mesh, const MeshSection& section, const StressField2& stress, bool axisymmetric) {
  const Line line = line_of(section.a, section.b);
  const double nx = -line.t.y, ny = line.t.x;
  const GaussRule rule = gauss_legendre(triangle_element(mesh.element_type).order / 2 + 2);
  SectionForces out;
  for (const MeshSection::Piece& p : section.pieces) {
    const double half = (p.end - p.start) / 2;
    out.length += 2 * half;
    for (std::size_t g = 0; g < rule.abscissa.size(); ++g) {
      const double s = p.start + half * (1 + rule.abscissa[g]);
      const Point2 x = section.at(s);
      const MeshPoint at = natural_point(mesh, p.element, x);
      const double xx = field_at(mesh, stress.xx, at), yy = field_at(mesh, stress.yy, at), xy = field_at(mesh, stress.xy, at);
      const double qx = xx * nx + xy * ny, qy = xy * nx + yy * ny;
      const double sigma_n = qx * nx + qy * ny, tau = qx * line.t.x + qy * line.t.y;
      const double ds = rule.weight[g] * half * (axisymmetric ? x.x : 1);
      out.normal += sigma_n * ds, out.shear += tau * ds, out.moment += sigma_n * (s - line.length / 2) * ds;
    }
  }
  return out;
}

}
