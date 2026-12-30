#include "grain/geo/mesh_locator.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr int kNewtonIterations = 20;
constexpr double kNaturalTolerance = 1e-13;
constexpr double kOutsideLimit = 0.5;
constexpr double kInsideTolerance = 1e-12;

const Point2& node_at(const Mesh& mesh, int n) { return mesh.nodes[static_cast<std::size_t>(n)]; }

}

MeshLocator::MeshLocator(const Mesh& mesh) : mesh_(mesh), element_(triangle_element(mesh.element_type)) {
  if (mesh.nodes.empty() || mesh.elements.empty()) throw Error("localisation : maillage vide");
  double x1 = mesh.nodes[0].x, y1 = mesh.nodes[0].y;
  x0_ = x1, y0_ = y1;
  for (const Point2& q : mesh.nodes) {
    x0_ = std::min(x0_, q.x), x1 = std::max(x1, q.x);
    y0_ = std::min(y0_, q.y), y1 = std::max(y1, q.y);
  }
  const double w = std::max(x1 - x0_, 1e-300), h = std::max(y1 - y0_, 1e-300);
  const double ne = static_cast<double>(mesh.elements.size());
  nx_ = std::max(1, static_cast<int>(std::lround(std::sqrt(ne * w / h))));
  ny_ = std::max(1, static_cast<int>(std::lround(std::sqrt(ne * h / w))));
  nx_ = std::min(nx_, static_cast<int>(mesh.elements.size())), ny_ = std::min(ny_, static_cast<int>(mesh.elements.size()));
  dx_ = w / nx_, dy_ = h / ny_;
  cells_.assign(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_), {});
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    const auto& nodes = mesh.elements[e];
    double ex0 = node_at(mesh, nodes[0]).x, ex1 = ex0, ey0 = node_at(mesh, nodes[0]).y, ey1 = ey0;
    for (int n : nodes) {
      const Point2& q = node_at(mesh, n);
      ex0 = std::min(ex0, q.x), ex1 = std::max(ex1, q.x), ey0 = std::min(ey0, q.y), ey1 = std::max(ey1, q.y);
    }
    for (int j : cell_range(ey0, ey1, y0_, dy_, ny_))
      for (int i : cell_range(ex0, ex1, x0_, dx_, nx_))
        cells_[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_) + static_cast<std::size_t>(i)].push_back(
            static_cast<int>(e));
  }
}

std::vector<int> MeshLocator::cell_range(double lo, double hi, double origin, double size, int count) const {
  const int a = std::clamp(static_cast<int>(std::floor((lo - origin) / size)) - 1, 0, count - 1);
  const int b = std::clamp(static_cast<int>(std::floor((hi - origin) / size)) + 1, 0, count - 1);
  std::vector<int> out;
  for (int k = a; k <= b; ++k) out.push_back(k);
  return out;
}

MeshPoint natural_point(const Mesh& mesh, int element, const Point2& x, double* outside) {
  const TriangleElement& type = triangle_element(mesh.element_type);
  const auto& nodes = mesh.elements[static_cast<std::size_t>(element)];
  const Point2 &a = node_at(mesh, nodes[0]), &b = node_at(mesh, nodes[1]), &c = node_at(mesh, nodes[2]);
  const double det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
  double xi = ((x.x - a.x) * (c.y - a.y) - (c.x - a.x) * (x.y - a.y)) / det;
  double eta = ((b.x - a.x) * (x.y - a.y) - (x.x - a.x) * (b.y - a.y)) / det;
  ShapeVector N;
  ShapeGradient dN;
  for (int it = 0; it < kNewtonIterations; ++it) {
    triangle_shape(type, xi, eta, N, dN);
    double rx = x.x, ry = x.y, j11 = 0, j12 = 0, j21 = 0, j22 = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      const Point2& q = node_at(mesh, nodes[i]);
      const auto k = static_cast<Eigen::Index>(i);
      rx -= N(k) * q.x, ry -= N(k) * q.y;
      j11 += q.x * dN(k, 0), j12 += q.x * dN(k, 1), j21 += q.y * dN(k, 0), j22 += q.y * dN(k, 1);
    }
    const double dj = j11 * j22 - j12 * j21;
    const double dxi = (j22 * rx - j12 * ry) / dj, deta = (j11 * ry - j21 * rx) / dj;
    xi += dxi, eta += deta;
    if (std::abs(dxi) + std::abs(deta) <= kNaturalTolerance) break;
  }
  if (outside) *outside = -std::min({xi, eta, 1 - xi - eta});
  xi = std::max(xi, 0.0), eta = std::max(eta, 0.0);
  if (xi + eta > 1) {
    const double s = xi + eta;
    xi /= s, eta /= s;
  }
  return {element, xi, eta};
}

MeshPoint MeshLocator::locate(const Point2& x, int hint) const {
  if (hint >= 0) {
    double outside = 0;
    const MeshPoint p = natural_point(mesh_, hint, x, &outside);
    if (outside <= kInsideTolerance) return p;
  }
  const int i = std::clamp(static_cast<int>(std::floor((x.x - x0_) / dx_)), 0, nx_ - 1);
  const int j = std::clamp(static_cast<int>(std::floor((x.y - y0_) / dy_)), 0, ny_ - 1);
  MeshPoint best;
  double least = kOutsideLimit;
  for (int e : cells_[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_) + static_cast<std::size_t>(i)]) {
    double outside = 0;
    const MeshPoint p = natural_point(mesh_, e, x, &outside);
    if (outside < least) best = p, least = outside;
    if (least <= kInsideTolerance) break;
  }
  if (best.element < 0)
    throw Error("localisation : point (" + std::to_string(x.x) + ", " + std::to_string(x.y) + ") hors du maillage");
  return best;
}

double MeshLocator::interpolate(const std::vector<double>& nodal, const Point2& x, int hint) const {
  const MeshPoint m = locate(x, hint);
  ShapeVector N;
  ShapeGradient dN;
  triangle_shape(element_, m.xi, m.eta, N, dN);
  const auto& nodes = mesh_.elements[static_cast<std::size_t>(m.element)];
  double v = 0;
  for (std::size_t k = 0; k < nodes.size(); ++k) v += N(static_cast<Eigen::Index>(k)) * nodal[static_cast<std::size_t>(nodes[k])];
  return v;
}

}
