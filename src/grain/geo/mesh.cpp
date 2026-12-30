#include <algorithm>
#include <array>
#include <cmath>
#include <string>

#include "grain/core.h"
#include "grain/geo/project.h"

namespace grain::geo {

namespace {

constexpr double kRoundOff = 1e-9;

std::vector<double> breakpoints(double lo, double hi, std::vector<double> inner, const std::string& what) {
  std::sort(inner.begin(), inner.end());
  std::vector<double> out{lo};
  for (double v : inner) {
    if (!(v > lo && v < hi))
      throw Error("maillage : " + what + " " + std::to_string(v) + " hors de l'intervalle ouvert (" + std::to_string(lo) +
                  ", " + std::to_string(hi) + ")");
    if (v == out.back()) throw Error("maillage : " + what + " " + std::to_string(v) + " donnée deux fois");
    out.push_back(v);
  }
  out.push_back(hi);
  return out;
}

struct GridLine {
  std::vector<double> coordinate;
  std::vector<int> cell;
};

GridLine subdivide(const std::vector<double>& breaks, double h) {
  GridLine g;
  g.coordinate.push_back(breaks.front());
  for (std::size_t k = 1; k < breaks.size(); ++k) {
    const double size = breaks[k] - breaks[k - 1];
    const int n = std::max(1, static_cast<int>(std::ceil(size / h - kRoundOff)));
    for (int i = 1; i <= n; ++i) {
      g.coordinate.push_back(i == n ? breaks[k] : breaks[k - 1] + size * i / n);
      g.cell.push_back(static_cast<int>(k) - 1);
    }
  }
  return g;
}

}

int node_count(ElementType type) {
  constexpr int kT6Nodes = 6, kT15Nodes = 15;
  return type == ElementType::T6 ? kT6Nodes : kT15Nodes;
}

Mesh mesh_layered_rectangle(double x0, double x1, double y_bottom, double y_top,
                            const std::vector<double>& layer_boundaries, const std::vector<double>& vertical_cuts,
                            double h) {
  if (!(x1 > x0) || !(y_top > y_bottom)) throw Error("maillage : rectangle vide ou inversé");
  if (!(h > 0)) throw Error("maillage : taille d'élément h <= 0");
  const GridLine gx = subdivide(breakpoints(x0, x1, vertical_cuts, "coupure verticale"), h);
  const GridLine gy = subdivide(breakpoints(y_bottom, y_top, layer_boundaries, "limite de couche"), h);
  const int nx = static_cast<int>(gx.cell.size()), ny = static_cast<int>(gy.cell.size());
  const int columns = gx.cell.back() + 1;
  const int fine_x = 2 * nx + 1, fine_y = 2 * ny + 1;
  Mesh mesh;
  mesh.cluster_count = columns * (gy.cell.back() + 1);
  mesh.nodes.resize(static_cast<std::size_t>(fine_x) * static_cast<std::size_t>(fine_y));
  auto fine = [&](const std::vector<double>& c, int i) {
    return i % 2 == 0 ? c[static_cast<std::size_t>(i / 2)]
                      : 0.5 * (c[static_cast<std::size_t>(i / 2)] + c[static_cast<std::size_t>(i / 2 + 1)]);
  };
  for (int j = 0; j < fine_y; ++j)
    for (int i = 0; i < fine_x; ++i)
      mesh.nodes[static_cast<std::size_t>(j * fine_x + i)] = {fine(gx.coordinate, i), fine(gy.coordinate, j)};
  using Fine = std::array<int, 2>;
  auto id = [&](const Fine& f) { return f[1] * fine_x + f[0]; };
  auto triangle = [&](const Fine& a, const Fine& b, const Fine& c, int cluster) {
    auto mid = [](const Fine& p, const Fine& q) { return Fine{(p[0] + q[0]) / 2, (p[1] + q[1]) / 2}; };
    mesh.elements.push_back({id(a), id(b), id(c), id(mid(a, b)), id(mid(b, c)), id(mid(c, a))});
    mesh.element_cluster.push_back(cluster);
  };
  for (int cj = 0; cj < ny; ++cj)
    for (int ci = 0; ci < nx; ++ci) {
      const int cluster = gy.cell[static_cast<std::size_t>(cj)] * columns + gx.cell[static_cast<std::size_t>(ci)];
      const Fine p00{2 * ci, 2 * cj}, p10{2 * ci + 2, 2 * cj}, p11{2 * ci + 2, 2 * cj + 2}, p01{2 * ci, 2 * cj + 2};
      if ((ci + cj) % 2 == 0) {
        triangle(p00, p10, p11, cluster);
        triangle(p00, p11, p01, cluster);
      } else {
        triangle(p00, p10, p01, cluster);
        triangle(p10, p11, p01, cluster);
      }
    }
  return mesh;
}

}
