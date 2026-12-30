#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <string>

#include "grain/core.h"
#include "grain/geo/cut_graph.h"

namespace grain::geo {

namespace {

double cross(const Point2& o, const Point2& a, const Point2& b) {
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}
double distance(const Point2& a, const Point2& b) { return std::hypot(b.x - a.x, b.y - a.y); }

double projection(const Point2& a, const Point2& b, const Point2& p) {
  const double dx = b.x - a.x, dy = b.y - a.y;
  return ((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy);
}

double distance_to_segment(const Point2& a, const Point2& b, const Point2& p) {
  const double t = std::clamp(projection(a, b, p), 0.0, 1.0);
  return distance(p, {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)});
}

double signed_area(const std::vector<Point2>& v) {
  double a = 0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const Point2& p = v[i];
    const Point2& q = v[(i + 1) % v.size()];
    a += p.x * q.y - q.x * p.y;
  }
  return a / 2;
}

bool inside_polygon(const std::vector<Point2>& v, const Point2& p) {
  bool in = false;
  for (std::size_t i = 0, j = v.size() - 1; i < v.size(); j = i++) {
    const Point2& a = v[i];
    const Point2& b = v[j];
    if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
  }
  return in;
}

bool on_polygon_boundary(const std::vector<Point2>& v, const Point2& p, double tol) {
  for (std::size_t i = 0; i < v.size(); ++i)
    if (distance_to_segment(v[i], v[(i + 1) % v.size()], p) <= tol) return true;
  return false;
}

std::string polygon_name(std::size_t i) { return "polygone de sol " + std::to_string(i + 1); }

void require_geometry(bool ok, const std::string& msg) {
  if (!ok) throw Error("géométrie : " + msg);
}

bool finite(const Point2& p) { return std::isfinite(p.x) && std::isfinite(p.y); }

struct Loop {
  std::vector<Point2> vertices;
  std::vector<int> side_arc;
};

Loop distinct_vertices(const Loop& loop, double tol) {
  Loop out;
  for (std::size_t i = 0; i < loop.vertices.size(); ++i) {
    if (!out.vertices.empty() && distance(out.vertices.back(), loop.vertices[i]) <= tol) {
      out.side_arc.back() = loop.side_arc[i];
      continue;
    }
    out.vertices.push_back(loop.vertices[i]);
    out.side_arc.push_back(loop.side_arc[i]);
  }
  while (out.vertices.size() > 1 && distance(out.vertices.front(), out.vertices.back()) <= tol) {
    out.vertices.pop_back();
    out.side_arc.pop_back();
  }
  return out;
}

Loop chord_loop(const SoilPolygon& polygon, std::size_t index, std::vector<Arc>& arcs) {
  Loop out;
  const auto& v = polygon.vertices;
  for (std::size_t k = 0; k < v.size(); ++k) {
    const double angle = polygon.arc_angles.empty() ? 0.0 : polygon.arc_angles[k];
    out.vertices.push_back(v[k]);
    if (angle == 0) {
      out.side_arc.push_back(-1);
      continue;
    }
    const std::string who = polygon_name(index) + " : côté " + std::to_string(k + 1);
    arcs.push_back(arc_from_chord(v[k], v[(k + 1) % v.size()], angle, who.c_str()));
    const int id = static_cast<int>(arcs.size()) - 1;
    const int n = arc_chord_count(arcs.back());
    out.side_arc.push_back(id);
    for (int j = 1; j < n; ++j) {
      out.vertices.push_back(arc_point(arcs.back(), static_cast<double>(j) / n));
      out.side_arc.push_back(id);
    }
  }
  return out;
}

double segment_area(const Arc& arc, const Point2& p, const Point2& q) {
  const double ux = p.x - arc.centre.x, uy = p.y - arc.centre.y, vx = q.x - arc.centre.x, vy = q.y - arc.centre.y;
  const double phi = std::atan2(ux * vy - uy * vx, ux * vx + uy * vy);
  return arc.radius * arc.radius * (phi - std::sin(phi)) / 2;
}

bool segments_touch(const Point2& a, const Point2& b, const Point2& c, const Point2& d, double tol) {
  if (distance_to_segment(a, b, c) <= tol || distance_to_segment(a, b, d) <= tol ||
      distance_to_segment(c, d, a) <= tol || distance_to_segment(c, d, b) <= tol)
    return true;
  const double d1 = cross(a, b, c), d2 = cross(a, b, d), d3 = cross(c, d, a), d4 = cross(c, d, b);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

void validate_polygon(const std::vector<Point2>& v, std::size_t index, double tol, double model_size) {
  const std::string who = polygon_name(index);
  require_geometry(v.size() >= 3, who + " : moins de 3 sommets distincts");
  require_geometry(std::fabs(signed_area(v)) > tol * model_size, who + " : aire nulle");
  const std::size_t n = v.size();
  for (std::size_t i = 0; i < n; ++i) {
    const Point2& a = v[i];
    const Point2& b = v[(i + 1) % n];
    const Point2& c = v[(i + 2) % n];
    if (std::fabs(cross(a, b, c)) <= tol * distance(a, b) + tol * distance(b, c) &&
        (c.x - b.x) * (a.x - b.x) + (c.y - b.y) * (a.y - b.y) > 0)
      require_geometry(false, who + " : côtés " + std::to_string(i + 1) + " et " + std::to_string((i + 1) % n + 1) +
                                  " repliés l'un sur l'autre (polygone non simple)");
    for (std::size_t j = i + 2; j < n; ++j) {
      if (i == 0 && j == n - 1) continue;
      if (segments_touch(a, b, v[j], v[(j + 1) % n], tol))
        require_geometry(false, who + " : côtés " + std::to_string(i + 1) + " et " + std::to_string(j + 1) +
                                    " sécants (polygone non simple)");
    }
  }
}

struct InputSegment {
  Point2 a, b;
  int line = -1;
  int arc = -1;
};

double bounding_diagonal(const std::vector<Loop>& polygons, const std::vector<InputSegment>& lines, const Geometry& g) {
  double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
  auto add = [&](const Point2& p) {
    x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
  };
  for (const Loop& p : polygons)
    for (const Point2& v : p.vertices) add(v);
  for (const InputSegment& l : lines) add(l.a), add(l.b);
  for (const GeometryPoint& p : g.points) add(p.position);
  return std::hypot(x1 - x0, y1 - y0);
}

void validate(const Geometry& g) {
  require_geometry(!g.polygons.empty(), "aucun polygone de sol");
  for (std::size_t i = 0; i < g.polygons.size(); ++i) {
    require_geometry(g.polygons[i].refinement > 0, polygon_name(i) + " : facteur de raffinement <= 0");
    for (const Point2& v : g.polygons[i].vertices) require_geometry(finite(v), polygon_name(i) + " : coordonnée non finie");
    const auto& angles = g.polygons[i].arc_angles;
    require_geometry(angles.empty() || angles.size() == g.polygons[i].vertices.size(),
                     polygon_name(i) + " : un angle d'arc par sommet (ou aucun)");
    for (double a : angles) require_geometry(std::isfinite(a), polygon_name(i) + " : angle d'arc non fini");
  }
  for (std::size_t i = 0; i < g.lines.size(); ++i) {
    const std::string who = "ligne " + std::to_string(i + 1);
    require_geometry(g.lines[i].refinement > 0, who + " : facteur de raffinement <= 0");
    require_geometry(finite(g.lines[i].a) && finite(g.lines[i].b), who + " : coordonnée non finie");
    require_geometry(std::isfinite(g.lines[i].arc_angle), who + " : angle d'arc non fini");
  }
  for (std::size_t i = 0; i < g.points.size(); ++i) {
    const std::string who = "point " + std::to_string(i + 1);
    require_geometry(g.points[i].refinement > 0, who + " : facteur de raffinement <= 0");
    require_geometry(finite(g.points[i].position), who + " : coordonnée non finie");
  }
}

class VertexSet {
 public:
  explicit VertexSet(double tol) : tol_(tol) {}
  int add(const Point2& p) {
    for (std::size_t i = 0; i < points_.size(); ++i)
      if (distance(points_[i], p) <= tol_) return static_cast<int>(i);
    points_.push_back(p);
    return static_cast<int>(points_.size()) - 1;
  }
  const std::vector<Point2>& points() const { return points_; }

 private:
  double tol_;
  std::vector<Point2> points_;
};

std::vector<Point2> cut_points(const std::vector<InputSegment>& segments, std::size_t s,
                               const std::vector<Point2>& points, double tol) {
  const InputSegment& S = segments[s];
  std::vector<Point2> cuts{S.a, S.b};
  for (std::size_t t = 0; t < segments.size(); ++t) {
    if (t == s) continue;
    const InputSegment& T = segments[t];
    for (const Point2& e : {T.a, T.b})
      if (distance_to_segment(S.a, S.b, e) <= tol) cuts.push_back(e);
    const double d1 = cross(S.a, S.b, T.a), d2 = cross(S.a, S.b, T.b), d3 = cross(T.a, T.b, S.a),
                 d4 = cross(T.a, T.b, S.b);
    const bool cross_t = (d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0);
    const bool cross_s = (d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0);
    if (cross_t && cross_s) {
      const double u = d3 / (d3 - d4);
      cuts.push_back({S.a.x + u * (S.b.x - S.a.x), S.a.y + u * (S.b.y - S.a.y)});
    }
  }
  for (const Point2& p : points)
    if (distance_to_segment(S.a, S.b, p) <= tol) cuts.push_back(p);
  return cuts;
}

bool in_soil(const std::vector<std::vector<Point2>>& polygons, const Point2& p, double tol) {
  for (const auto& v : polygons)
    if (inside_polygon(v, p) || on_polygon_boundary(v, p, tol)) return true;
  return false;
}

struct HalfEdges {
  std::vector<std::array<int, 2>> edges;
  std::vector<int> next;
  int origin(int h) const { return edges[static_cast<std::size_t>(h / 2)][static_cast<std::size_t>(h % 2)]; }
  int target(int h) const { return edges[static_cast<std::size_t>(h / 2)][static_cast<std::size_t>(1 - h % 2)]; }
};

HalfEdges half_edges(const std::vector<Point2>& v, const std::vector<std::array<int, 2>>& edges) {
  HalfEdges he;
  he.edges = edges;
  std::vector<std::vector<int>> out(v.size());
  for (std::size_t e = 0; e < edges.size(); ++e) {
    out[static_cast<std::size_t>(edges[e][0])].push_back(static_cast<int>(2 * e));
    out[static_cast<std::size_t>(edges[e][1])].push_back(static_cast<int>(2 * e + 1));
  }
  auto angle = [&](int h) {
    const Point2& a = v[static_cast<std::size_t>(he.origin(h))];
    const Point2& b = v[static_cast<std::size_t>(he.target(h))];
    return std::atan2(b.y - a.y, b.x - a.x);
  };
  std::vector<int> position(2 * edges.size());
  for (auto& o : out) {
    std::sort(o.begin(), o.end(), [&](int p, int q) { return angle(p) < angle(q); });
    for (std::size_t k = 0; k < o.size(); ++k) position[static_cast<std::size_t>(o[k])] = static_cast<int>(k);
  }
  he.next.resize(2 * edges.size());
  for (std::size_t h = 0; h < he.next.size(); ++h) {
    const int twin = static_cast<int>(h ^ 1U);
    const auto& o = out[static_cast<std::size_t>(he.origin(twin))];
    const auto k = static_cast<std::size_t>(position[static_cast<std::size_t>(twin)]);
    he.next[h] = o[(k + o.size() - 1) % o.size()];
  }
  return he;
}

std::vector<std::vector<int>> loops_of(const HalfEdges& he, std::vector<int>& loop_of) {
  std::vector<std::vector<int>> loops;
  loop_of.assign(he.next.size(), -1);
  for (std::size_t h0 = 0; h0 < he.next.size(); ++h0) {
    if (loop_of[h0] >= 0) continue;
    std::vector<int> loop;
    for (int h = static_cast<int>(h0); loop_of[static_cast<std::size_t>(h)] < 0; h = he.next[static_cast<std::size_t>(h)]) {
      loop_of[static_cast<std::size_t>(h)] = static_cast<int>(loops.size());
      loop.push_back(h);
    }
    loops.push_back(std::move(loop));
  }
  return loops;
}

std::vector<Point2> loop_points(const HalfEdges& he, const std::vector<Point2>& v, const std::vector<int>& loop) {
  std::vector<Point2> pts;
  for (int h : loop) pts.push_back(v[static_cast<std::size_t>(he.origin(h))]);
  return pts;
}

Point2 interior_point(const std::vector<std::vector<Point2>>& loops) {
  std::vector<double> ys;
  for (const auto& l : loops)
    for (const Point2& p : l) ys.push_back(p.y);
  std::sort(ys.begin(), ys.end());
  ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
  Point2 best{0, 0};
  double best_score = -1;
  for (std::size_t k = 0; k + 1 < ys.size(); ++k) {
    const double y = (ys[k] + ys[k + 1]) / 2, gap = ys[k + 1] - ys[k];
    std::vector<double> xs;
    for (const auto& l : loops)
      for (std::size_t i = 0; i < l.size(); ++i) {
        const Point2& a = l[i];
        const Point2& b = l[(i + 1) % l.size()];
        if ((a.y > y) != (b.y > y)) xs.push_back(a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y));
      }
    std::sort(xs.begin(), xs.end());
    for (std::size_t i = 0; i + 1 < xs.size(); i += 2) {
      const double score = std::min(xs[i + 1] - xs[i], gap);
      if (score > best_score) best_score = score, best = {(xs[i] + xs[i + 1]) / 2, y};
    }
  }
  return best;
}

void rotate_to_lowest(std::vector<int>& loop, const std::vector<Point2>& v) {
  auto lower = [&](int a, int b) {
    const Point2& p = v[static_cast<std::size_t>(a)];
    const Point2& q = v[static_cast<std::size_t>(b)];
    return p.y < q.y || (p.y == q.y && p.x < q.x);
  };
  std::rotate(loop.begin(), std::min_element(loop.begin(), loop.end(), lower), loop.end());
}

int find_root(std::vector<int>& parent, int i) {
  while (parent[static_cast<std::size_t>(i)] != i) i = parent[static_cast<std::size_t>(i)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(i)])];
  return i;
}

std::vector<CutGraph::Face> faces(const std::vector<Point2>& v, std::vector<std::array<int, 2>> edges) {
  {
    const HalfEdges he = half_edges(v, edges);
    std::vector<int> loop_of;
    loops_of(he, loop_of);
    std::vector<std::array<int, 2>> separating;
    for (std::size_t e = 0; e < edges.size(); ++e)
      if (loop_of[2 * e] != loop_of[2 * e + 1]) separating.push_back(edges[e]);
    edges = std::move(separating);
  }
  const HalfEdges he = half_edges(v, edges);
  std::vector<int> loop_of;
  const auto loops = loops_of(he, loop_of);
  std::vector<int> parent(v.size());
  std::iota(parent.begin(), parent.end(), 0);
  for (const auto& e : edges) parent[static_cast<std::size_t>(find_root(parent, e[0]))] = find_root(parent, e[1]);

  std::vector<CutGraph::Face> out;
  std::vector<std::size_t> outer_loop;
  std::vector<std::vector<Point2>> points(loops.size());
  std::vector<double> area(loops.size());
  for (std::size_t l = 0; l < loops.size(); ++l) {
    points[l] = loop_points(he, v, loops[l]);
    area[l] = signed_area(points[l]);
    if (area[l] > 0) {
      out.emplace_back();
      outer_loop.push_back(l);
    }
  }
  for (std::size_t l = 0; l < loops.size(); ++l) {
    if (area[l] > 0) continue;
    const int component = find_root(parent, he.origin(loops[l][0]));
    int host = -1;
    for (std::size_t f = 0; f < out.size(); ++f) {
      const std::size_t o = outer_loop[f];
      if (find_root(parent, he.origin(loops[o][0])) == component) continue;
      if (!inside_polygon(points[o], points[l][0])) continue;
      if (host < 0 || area[o] < area[outer_loop[static_cast<std::size_t>(host)]]) host = static_cast<int>(f);
    }
    if (host >= 0) out[static_cast<std::size_t>(host)].loops.push_back({});
    if (host >= 0) {
      auto& loop = out[static_cast<std::size_t>(host)].loops.back();
      for (int h : loops[l]) loop.push_back(he.origin(h));
    }
  }
  for (std::size_t f = 0; f < out.size(); ++f) {
    std::vector<int> outer;
    for (int h : loops[outer_loop[f]]) outer.push_back(he.origin(h));
    out[f].loops.insert(out[f].loops.begin(), std::move(outer));
    std::vector<std::vector<Point2>> pts;
    double a = 0;
    for (auto& loop : out[f].loops) {
      rotate_to_lowest(loop, v);
      std::vector<Point2> p;
      for (int i : loop) p.push_back(v[static_cast<std::size_t>(i)]);
      a += signed_area(p);
      pts.push_back(std::move(p));
    }
    out[f].area = a;
    out[f].interior = interior_point(pts);
  }
  return out;
}

}

CutGraph cut_graph(const Geometry& geometry) {
  validate(geometry);
  CutGraph g;
  std::vector<Loop> loops;
  for (std::size_t i = 0; i < geometry.polygons.size(); ++i) loops.push_back(chord_loop(geometry.polygons[i], i, g.arcs));
  std::vector<InputSegment> line_segments;
  for (std::size_t i = 0; i < geometry.lines.size(); ++i) {
    const GeometryLine& l = geometry.lines[i];
    if (l.arc_angle == 0 || distance(l.a, l.b) == 0) {
      line_segments.push_back({l.a, l.b, static_cast<int>(i), -1});
      continue;
    }
    const std::string who = "ligne " + std::to_string(i + 1);
    g.arcs.push_back(arc_from_chord(l.a, l.b, l.arc_angle, who.c_str()));
    const int id = static_cast<int>(g.arcs.size()) - 1, n = arc_chord_count(g.arcs.back());
    for (int j = 0; j < n; ++j)
      line_segments.push_back({j == 0 ? l.a : arc_point(g.arcs.back(), static_cast<double>(j) / n),
                               j == n - 1 ? l.b : arc_point(g.arcs.back(), static_cast<double>(j + 1) / n),
                               static_cast<int>(i), id});
  }
  g.model_size = bounding_diagonal(loops, line_segments, geometry);
  g.tolerance = kRelativeTolerance * g.model_size;
  const double tol = g.tolerance;

  std::vector<std::vector<Point2>> polygons;
  std::vector<InputSegment> segments;
  for (std::size_t i = 0; i < loops.size(); ++i) {
    const Loop loop = distinct_vertices(loops[i], tol);
    polygons.push_back(loop.vertices);
    validate_polygon(polygons.back(), i, tol, g.model_size);
    const auto& v = loop.vertices;
    for (std::size_t k = 0; k < v.size(); ++k) segments.push_back({v[k], v[(k + 1) % v.size()], -1, loop.side_arc[k]});
  }
  for (const InputSegment& l : line_segments) {
    require_geometry(distance(l.a, l.b) > tol, "ligne " + std::to_string(l.line + 1) + " : longueur nulle");
    segments.push_back(l);
  }
  std::vector<Point2> kept_points;
  g.point_vertex.assign(geometry.points.size(), -1);
  for (const GeometryPoint& p : geometry.points)
    if (in_soil(polygons, p.position, tol)) kept_points.push_back(p.position);

  VertexSet vertices(tol);
  struct EdgeInfo {
    bool polygon = false;
    std::vector<int> lines;
    int arc = -1;
  };
  std::map<std::pair<int, int>, EdgeInfo> cut;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const InputSegment& S = segments[s];
    std::vector<std::pair<double, int>> along;
    for (const Point2& p : cut_points(segments, s, kept_points, tol)) along.push_back({projection(S.a, S.b, p), vertices.add(p)});
    std::sort(along.begin(), along.end());
    for (std::size_t k = 0; k + 1 < along.size(); ++k) {
      const int a = along[k].second, b = along[k + 1].second;
      if (a == b) continue;
      EdgeInfo& info = cut[{std::min(a, b), std::max(a, b)}];
      if (info.arc < 0) info.arc = S.arc;
      if (S.line < 0) info.polygon = true;
      else if (std::find(info.lines.begin(), info.lines.end(), S.line) == info.lines.end()) info.lines.push_back(S.line);
    }
  }
  std::vector<int> point_id(geometry.points.size(), -1);
  for (std::size_t i = 0; i < geometry.points.size(); ++i)
    if (in_soil(polygons, geometry.points[i].position, tol)) point_id[i] = vertices.add(geometry.points[i].position);
  const auto& all = vertices.points();
  std::vector<int> renumber(all.size(), -1);
  auto use = [&](int i) {
    if (renumber[static_cast<std::size_t>(i)] < 0) {
      renumber[static_cast<std::size_t>(i)] = static_cast<int>(g.vertices.size());
      g.vertices.push_back(all[static_cast<std::size_t>(i)]);
    }
    return renumber[static_cast<std::size_t>(i)];
  };
  g.line_edges.resize(geometry.lines.size());
  for (const auto& [key, info] : cut) {
    const Point2& a = all[static_cast<std::size_t>(key.first)];
    const Point2& b = all[static_cast<std::size_t>(key.second)];
    if (!info.polygon && !in_soil(polygons, {(a.x + b.x) / 2, (a.y + b.y) / 2}, tol)) continue;
    const int e = static_cast<int>(g.edges.size());
    g.edges.push_back({use(key.first), use(key.second)});
    g.edge_arc.push_back(info.arc);
    for (int l : info.lines) g.line_edges[static_cast<std::size_t>(l)].push_back(e);
  }
  for (std::size_t i = 0; i < geometry.points.size(); ++i)
    if (point_id[i] >= 0) g.point_vertex[i] = use(point_id[i]);

  for (CutGraph::Face& f : faces(g.vertices, g.edges)) {
    for (std::size_t p = polygons.size(); p-- > 0;)
      if (inside_polygon(polygons[p], f.interior)) {
        f.polygon = static_cast<int>(p);
        break;
      }
    if (f.polygon >= 0) g.clusters.push_back(std::move(f));
  }
  std::map<std::pair<int, int>, int> edge_of;
  for (std::size_t e = 0; e < g.edges.size(); ++e)
    edge_of[{std::min(g.edges[e][0], g.edges[e][1]), std::max(g.edges[e][0], g.edges[e][1])}] = static_cast<int>(e);
  for (CutGraph::Face& f : g.clusters)
    for (const auto& loop : f.loops)
      for (std::size_t k = 0; k < loop.size(); ++k) {
        const int u = loop[k], w = loop[(k + 1) % loop.size()];
        const auto it = edge_of.find({std::min(u, w), std::max(u, w)});
        if (it == edge_of.end() || g.edge_arc[static_cast<std::size_t>(it->second)] < 0) continue;
        f.area += segment_area(g.arcs[static_cast<std::size_t>(g.edge_arc[static_cast<std::size_t>(it->second)])],
                               g.vertices[static_cast<std::size_t>(u)], g.vertices[static_cast<std::size_t>(w)]);
      }
  std::stable_sort(g.clusters.begin(), g.clusters.end(), [&](const CutGraph::Face& a, const CutGraph::Face& b) {
    if (a.polygon != b.polygon) return a.polygon < b.polygon;
    const Point2& p = g.vertices[static_cast<std::size_t>(a.loops[0][0])];
    const Point2& q = g.vertices[static_cast<std::size_t>(b.loops[0][0])];
    return p.y < q.y || (p.y == q.y && p.x < q.x);
  });
  return g;
}

int cluster_containing(const CutGraph& graph, const Point2& p) {
  for (std::size_t c = 0; c < graph.clusters.size(); ++c) {
    const auto& loops = graph.clusters[c].loops;
    auto points = [&](const std::vector<int>& loop) {
      std::vector<Point2> v;
      for (int i : loop) v.push_back(graph.vertices[static_cast<std::size_t>(i)]);
      return v;
    };
    const std::vector<Point2> outer = points(loops[0]);
    if (!inside_polygon(outer, p) && !on_polygon_boundary(outer, p, graph.tolerance)) continue;
    bool in_hole = false;
    for (std::size_t h = 1; h < loops.size() && !in_hole; ++h) {
      const std::vector<Point2> hole = points(loops[h]);
      in_hole = inside_polygon(hole, p) && !on_polygon_boundary(hole, p, graph.tolerance);
    }
    if (!in_hole) return static_cast<int>(c);
  }
  return -1;
}

Partition partition(const Geometry& geometry) { return partition_of(cut_graph(geometry)); }

Partition partition_of(const CutGraph& g) {
  Partition out;
  out.model_size = g.model_size;
  for (const auto& e : g.edges)
    out.segments.push_back({g.vertices[static_cast<std::size_t>(e[0])], g.vertices[static_cast<std::size_t>(e[1])]});
  for (const CutGraph::Face& f : g.clusters) {
    Cluster c;
    for (const auto& loop : f.loops) {
      std::vector<Point2> pts;
      for (int i : loop) pts.push_back(g.vertices[static_cast<std::size_t>(i)]);
      c.boundary.push_back(std::move(pts));
    }
    c.polygon = f.polygon;
    c.area = f.area;
    c.interior = f.interior;
    out.clusters.push_back(std::move(c));
  }
  return out;
}

}
