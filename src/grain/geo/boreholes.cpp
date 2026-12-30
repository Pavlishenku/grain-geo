#include "grain/geo/boreholes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw Error("sondages : " + msg);
}

std::string borehole_name(const Borehole& b) {
  char x[32];
  std::snprintf(x, sizeof x, "%g", b.x);
  return std::string("sondage x = ") + x + " m";
}

std::vector<Borehole> checked_boreholes(const Stratigraphy& s) {
  require(!s.boreholes.empty(), "aucun sondage");
  require(std::isfinite(s.x_min) && std::isfinite(s.x_max) && std::isfinite(s.y_base),
          "étendue ou base du modèle non finie");
  require(s.x_max > s.x_min, "x_max <= x_min");
  std::vector<Borehole> b = s.boreholes;
  std::sort(b.begin(), b.end(), [](const Borehole& p, const Borehole& q) { return p.x < q.x; });
  const std::size_t n = b.front().tops.size();
  require(n >= 1, borehole_name(b.front()) + " : aucune couche");
  for (std::size_t k = 0; k < b.size(); ++k) {
    const std::string who = borehole_name(b[k]);
    require(std::isfinite(b[k].x), "abscisse de sondage non finie");
    require(b[k].x >= s.x_min && b[k].x <= s.x_max, who + " : hors de [x_min, x_max]");
    require(k == 0 || b[k].x > b[k - 1].x, who + " : deux sondages à la même abscisse");
    require(b[k].tops.size() == n, who + " : nombre de couches différent des autres sondages");
    require(!b[k].phreatic || std::isfinite(*b[k].phreatic), who + " : niveau de nappe non fini");
    for (std::size_t i = 0; i < n; ++i) {
      require(std::isfinite(b[k].tops[i]), who + " : toit de couche non fini");
      const double below = i + 1 < n ? b[k].tops[i + 1] : s.y_base;
      require(b[k].tops[i] >= below, who + " : toit de la couche " + std::to_string(i + 1) + " sous son mur");
    }
  }
  return b;
}

std::vector<double> breakpoints(const std::vector<Borehole>& b, const Stratigraphy& s) {
  std::vector<double> x{s.x_min};
  for (const Borehole& h : b)
    if (h.x > x.back()) x.push_back(h.x);
  if (s.x_max > x.back()) x.push_back(s.x_max);
  return x;
}

double boundary_at(const std::vector<Borehole>& b, const Stratigraphy& s, std::size_t j, double x) {
  auto y = [&](const Borehole& h) { return j < h.tops.size() ? h.tops[j] : s.y_base; };
  if (x <= b.front().x) return y(b.front());
  if (x >= b.back().x) return y(b.back());
  const auto right = std::upper_bound(b.begin(), b.end(), x, [](double v, const Borehole& h) { return v < h.x; });
  const Borehole& r = *right;
  const Borehole& l = *(right - 1);
  const double t = (x - l.x) / (r.x - l.x);
  return y(l) + t * (y(r) - y(l));
}

}

std::vector<std::vector<SoilPolygon>> layer_polygons(const Stratigraphy& s) {
  const std::vector<Borehole> b = checked_boreholes(s);
  const std::vector<double> x = breakpoints(b, s);
  const std::size_t n = b.front().tops.size();
  double y_top = s.y_base;
  for (const Borehole& h : b) y_top = std::max(y_top, h.tops.front());
  const double tol = kRelativeTolerance * std::hypot(s.x_max - s.x_min, y_top - s.y_base);
  std::vector<std::vector<SoilPolygon>> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<double> top, bottom;
    for (double xk : x) top.push_back(boundary_at(b, s, i, xk)), bottom.push_back(boundary_at(b, s, i + 1, xk));
    auto thick = [&](std::size_t k) { return top[k] - bottom[k] > tol; };
    std::size_t start = 0;
    for (std::size_t k = 0; k + 1 < x.size(); ++k) {
      const bool filled = thick(k) || thick(k + 1);
      const bool closes = !filled || !thick(k + 1) || k + 2 == x.size();
      if (!filled) {
        start = k + 1;
        continue;
      }
      if (!closes) continue;
      SoilPolygon p;
      for (std::size_t m = start; m <= k + 1; ++m)
        if (thick(m)) p.vertices.push_back({x[m], bottom[m]});
        else if (m == start || m == k + 1) p.vertices.push_back({x[m], bottom[m]});
      for (std::size_t m = k + 2; m-- > start;)
        if (thick(m)) p.vertices.push_back({x[m], top[m]});
      out[i].push_back(std::move(p));
      start = k + 1;
    }
  }
  return out;
}

PhreaticLevel borehole_phreatic_level(const Stratigraphy& s) {
  const std::vector<Borehole> b = checked_boreholes(s);
  PhreaticLevel level;
  for (const Borehole& h : b) {
    require(h.phreatic.has_value(), borehole_name(h) + " : sans niveau de nappe");
    level.points.push_back({h.x, *h.phreatic});
  }
  return level;
}

}
