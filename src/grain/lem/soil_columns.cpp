#include "grain/lem/soil_columns.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "grain/core.h"

namespace grain::lem {

namespace {

using Edge = std::array<Point2, 2>;
constexpr double kNoWater = -std::numeric_limits<double>::infinity();

double polyline_at(const std::vector<Point2>& p, double x) {
  if (p.empty()) return kNoWater;
  if (x <= p.front().x) return p.front().y;
  if (x >= p.back().x) return p.back().y;
  const auto right = std::upper_bound(p.begin(), p.end(), x, [](double v, const Point2& q) { return v < q.x; });
  return line_through(*(right - 1), *right).at(x);
}

bool inside(const geo::Cluster& cluster, const Point2& p) {
  bool in = false;
  for (const std::vector<Point2>& loop : cluster.boundary)
    for (std::size_t i = 0, j = loop.size() - 1; i < loop.size(); j = i++) {
      const Point2 &a = loop[i], &b = loop[j];
      if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
    }
  return in;
}

std::vector<Edge> non_vertical_edges(const geo::Partition& partition, double tolerance) {
  std::vector<Edge> out;
  for (const Edge& s : partition.segments) {
    if (std::fabs(s[1].x - s[0].x) <= tolerance) continue;
    out.push_back(s[0].x < s[1].x ? s : Edge{s[1], s[0]});
  }
  return out;
}

std::vector<double> slab_limits(const geo::Partition& partition, const std::vector<Edge>& edges,
                                const std::vector<Point2>& level, double tolerance) {
  std::vector<double> x;
  for (const Edge& s : partition.segments) x.insert(x.end(), {s[0].x, s[1].x});
  const auto [lo_it, hi_it] = std::minmax_element(x.begin(), x.end());
  const double lo = *lo_it, hi = *hi_it;
  std::vector<Edge> water;
  if (!level.empty()) {
    if (level.front().x > lo) water.push_back({Point2{lo, level.front().y}, level.front()});
    for (std::size_t i = 0; i + 1 < level.size(); ++i) water.push_back({level[i], level[i + 1]});
    if (level.back().x < hi) water.push_back({level.back(), Point2{hi, level.back().y}});
  }
  for (const Point2& p : level)
    if (p.x > lo && p.x < hi) x.push_back(p.x);
  for (const Edge& w : water)
    for (const Edge& s : edges) {
      const double left = std::max(w[0].x, s[0].x), right = std::min(w[1].x, s[1].x);
      if (right <= left) continue;
      const Line lw = line_through(w[0], w[1]), ls = line_through(s[0], s[1]);
      const double d0 = lw.at(left) - ls.at(left), d1 = lw.at(right) - ls.at(right);
      if (d0 * d1 < 0) x.push_back(left + (right - left) * d0 / (d0 - d1));
    }
  std::sort(x.begin(), x.end());
  std::vector<double> out;
  for (const double v : x)
    if (out.empty() || v - out.back() > tolerance) out.push_back(v);
  return out;
}

std::vector<Point2> clip(const std::vector<Point2>& polygon, const HalfPlane& h) {
  std::vector<Point2> out;
  const auto side = [&h](const Point2& p) {
    return h.normal.x * (p.x - h.point.x) + h.normal.y * (p.y - h.point.y);
  };
  for (std::size_t i = 0; i < polygon.size(); ++i) {
    const Point2 &a = polygon[i], &b = polygon[(i + 1) % polygon.size()];
    const double da = side(a), db = side(b);
    if (da >= 0) out.push_back(a);
    if ((da > 0 && db < 0) || (da < 0 && db > 0)) {
      const double t = da / (da - db);
      out.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
    }
  }
  return out;
}

struct PolygonArea {
  double area = 0;
  Point2 centroid;
};
PolygonArea polygon_area(const std::vector<Point2>& p) {
  PolygonArea out;
  if (p.size() < 3) return out;
  double a2 = 0, mx = 0, my = 0;
  for (std::size_t i = 1; i + 1 < p.size(); ++i) {
    const double ux = p[i].x - p[0].x, uy = p[i].y - p[0].y;
    const double vx = p[i + 1].x - p[0].x, vy = p[i + 1].y - p[0].y;
    const double cross = ux * vy - vx * uy;
    a2 += cross;
    mx += cross * (ux + vx);
    my += cross * (uy + vy);
  }
  out.area = std::fabs(a2) / 2;
  if (a2 != 0) out.centroid = {p[0].x + mx / (3 * a2), p[0].y + my / (3 * a2)};
  return out;
}

}

Line line_through(const Point2& a, const Point2& b) {
  const double slope = (b.y - a.y) / (b.x - a.x);
  return {slope, a.y - slope * a.x};
}

SoilColumns::SoilColumns(const SlopeModel& model) : level_(model.phreatic.points) {
  const geo::Partition partition = geo::partition(model.geometry);
  tolerance_ = geo::kRelativeTolerance * partition.model_size;
  const std::vector<Edge> edges = non_vertical_edges(partition, tolerance_);
  const std::vector<double> x = slab_limits(partition, edges, level_, tolerance_);
  for (std::size_t k = 0; k + 1 < x.size(); ++k) {
    Slab slab{x[k], x[k + 1], {}};
    const double mid = (x[k] + x[k + 1]) / 2;
    std::vector<std::pair<double, Line>> lines;
    for (const Edge& e : edges)
      if (e[0].x <= mid && e[1].x >= mid) {
        const Line l = line_through(e[0], e[1]);
        lines.push_back({l.at(mid), l});
      }
    std::sort(lines.begin(), lines.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
    require(lines.size() >= 2, "équilibre limite : le massif de sol est interrompu entre deux abscisses");
    const double water = water_level(mid);
    const double wa = water_level(x[k] + (x[k + 1] - x[k]) / 4), wb = water_level(x[k + 1] - (x[k + 1] - x[k]) / 4);
    for (std::size_t i = 0; i + 1 < lines.size(); ++i) {
      const Point2 middle{mid, (lines[i].first + lines[i + 1].first) / 2};
      int material = -1;
      for (const geo::Cluster& c : partition.clusters)
        if (inside(c, middle)) material = model.polygon_material[static_cast<std::size_t>(c.polygon)];
      require(material >= 0, "équilibre limite : cavité dans le massif de sol, la colonne sous le terrain doit être "
                             "continue");
      const Line &low = lines[i].second, &high = lines[i + 1].second;
      if (water >= lines[i + 1].first) slab.layers.push_back({low, high, material, true});
      else if (water <= lines[i].first) slab.layers.push_back({low, high, material, false});
      else {
        const double width = (x[k + 1] - x[k]) / 2;
        const Line level = line_through({mid - width / 2, wa}, {mid + width / 2, wb});
        slab.layers.push_back({low, level, material, true});
        slab.layers.push_back({level, high, material, false});
      }
    }
    slabs_.push_back(std::move(slab));
  }
}

std::size_t SoilColumns::slab_at(double x, bool from_left) const {
  std::size_t lo = 0, hi = slabs_.size() - 1;
  while (lo < hi) {
    const std::size_t m = (lo + hi) / 2;
    const bool before = from_left ? x <= slabs_[m].x1 : x < slabs_[m].x1;
    if (before) hi = m;
    else lo = m + 1;
  }
  return lo;
}

int SoilColumns::material_at(std::size_t slab, double x, double y) const {
  const std::vector<Layer>& layers = slabs_[slab].layers;
  if (y < layers.front().bottom.at(x) - tolerance_) return -1;
  for (const Layer& l : layers)
    if (y < l.top.at(x) - tolerance_) return l.material;
  return y <= layers.back().top.at(x) + tolerance_ ? layers.back().material : -1;
}

double SoilColumns::bedrock(std::size_t slab, double x, const std::vector<SlopeMaterial>& materials) const {
  const std::vector<Layer>& layers = slabs_[slab].layers;
  for (std::size_t i = layers.size(); i-- > 0;)
    if (materials[static_cast<std::size_t>(layers[i].material)].strength == SlopeMaterial::Strength::Impenetrable)
      return layers[i].top.at(x);
  return -std::numeric_limits<double>::infinity();
}

double SoilColumns::water_level(double x) const { return polyline_at(level_, x); }

SoilWeight SoilColumns::weigh(double x0, double x1, const std::vector<HalfPlane>& region,
                              const std::vector<SlopeMaterial>& materials) const {
  SoilWeight out;
  double mx = 0, my = 0;
  const std::size_t last = slab_at(x1, true);
  for (std::size_t k = slab_at(x0); k <= last; ++k) {
    const double a = std::max(x0, slabs_[k].x0), b = std::min(x1, slabs_[k].x1);
    if (b <= a) continue;
    for (const Layer& l : slabs_[k].layers) {
      std::vector<Point2> p{{a, l.bottom.at(a)}, {b, l.bottom.at(b)}, {b, l.top.at(b)}, {a, l.top.at(a)}};
      for (const HalfPlane& h : region) p = clip(p, h);
      const PolygonArea part = polygon_area(p);
      const SlopeMaterial& m = materials[static_cast<std::size_t>(l.material)];
      const double w = part.area * (l.saturated ? m.gamma_sat : m.gamma_unsat);
      out.area += part.area;
      out.weight += w;
      mx += w * part.centroid.x;
      my += w * part.centroid.y;
    }
  }
  if (out.weight > 0) out.centroid = {mx / out.weight, my / out.weight};
  return out;
}

double SoilColumns::overburden(double x, double y, const std::vector<SlopeMaterial>& materials) const {
  double sigma = 0;
  for (const Layer& l : slabs_[slab_at(x)].layers) {
    const SlopeMaterial& m = materials[static_cast<std::size_t>(l.material)];
    const double height = l.top.at(x) - std::max(y, l.bottom.at(x));
    if (height > 0) sigma += height * (l.saturated ? m.gamma_sat : m.gamma_unsat);
  }
  return sigma;
}

std::vector<SegmentPiece> SoilColumns::cut(const Point2& a, const Point2& b) const {
  struct Interval {
    double t0, t1;
    int material;
  };
  std::vector<Interval> found;
  const double dx = b.x - a.x, dy = b.y - a.y;
  const std::size_t first = slab_at(std::min(a.x, b.x)), last = slab_at(std::max(a.x, b.x), true);
  for (std::size_t k = std::min(first, last); k <= std::max(first, last); ++k)
    for (const Layer& l : slabs_[k].layers) {
      double t0 = 0, t1 = 1;
      const auto keep = [&t0, &t1](double g, double dg) {
        if (dg > 0) t0 = std::max(t0, -g / dg);
        else if (dg < 0) t1 = std::min(t1, -g / dg);
        else if (g < 0) t1 = -1;
      };
      keep(a.y - l.bottom.at(a.x), dy - l.bottom.slope * dx);
      keep(l.top.at(a.x) - a.y, l.top.slope * dx - dy);
      if (dx != 0) {
        keep(a.x - slabs_[k].x0, dx);
        keep(slabs_[k].x1 - a.x, -dx);
      }
      if (t1 > t0) found.push_back({t0, t1, l.material});
    }
  std::sort(found.begin(), found.end(), [](const Interval& p, const Interval& q) { return p.t0 < q.t0; });
  std::vector<SegmentPiece> out;
  double done = 0;
  for (const Interval& i : found) {
    const double t0 = std::max(i.t0, done);
    if (i.t1 <= t0) continue;
    out.push_back({{a.x + t0 * dx, a.y + t0 * dy}, {a.x + i.t1 * dx, a.y + i.t1 * dy}, i.material});
    done = i.t1;
  }
  return out;
}

}
