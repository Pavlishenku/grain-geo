#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>

#include "grain/core.h"
#include "grain/geo/cut_graph.h"
#include "grain/geo/delaunay.h"
#include "grain/geo/geometry.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

namespace {

constexpr double kTriangulatedFraction = 0.1;
constexpr double kRefinedFraction = 0.9;
constexpr int kProgressInterval = 64;
constexpr double kEquilateralArea = 0.4330127018922193;

constexpr double kMaxMinAngle = 34.0;

double distance_to_segment(const Point2& a, const Point2& b, const Point2& p) {
  const double dx = b.x - a.x, dy = b.y - a.y;
  const double t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy), 0.0, 1.0);
  return std::hypot(p.x - a.x - t * dx, p.y - a.y - t * dy);
}

double coarseness_ratio(Coarseness c) {
  switch (c) {
    case Coarseness::VeryCoarse: return 2.0;
    case Coarseness::Coarse: return 4.0 / 3;
    case Coarseness::Medium: return 1.0;
    case Coarseness::Fine: return 2.0 / 3;
    case Coarseness::VeryFine: return 0.5;
  }
  return 1.0;
}

void validate(const MeshOptions& o) {
  auto require = [](bool ok, const std::string& msg) {
    if (!ok) throw Error("maillage : " + msg);
  };
  require(o.min_angle >= 0 && o.min_angle <= kMaxMinAngle, "angle minimal cible hors de [0, 34] degrés");
  require(o.gradation > 0 && std::isfinite(o.gradation), "gradation <= 0");
  require(o.max_elements > 0, "nombre maximal d'éléments <= 0");
}

class SizeFunction {
 public:
  SizeFunction(const Geometry& geometry, const CutGraph& graph, const MeshOptions& options)
      : graph_(graph), g_(options.gradation) {
    l_e_ = kMediumSizeFactor * coarseness_ratio(options.coarseness) * graph.model_size;
    polygon_r_.resize(geometry.polygons.size());
    polygon_edges_.resize(geometry.polygons.size());
    for (std::size_t p = 0; p < geometry.polygons.size(); ++p) polygon_r_[p] = geometry.polygons[p].refinement;
    for (const CutGraph::Face& f : graph.clusters)
      for (const auto& loop : f.loops)
        for (std::size_t k = 0; k < loop.size(); ++k)
          polygon_edges_[static_cast<std::size_t>(f.polygon)].push_back({loop[k], loop[(k + 1) % loop.size()]});
    for (std::size_t l = 0; l < geometry.lines.size(); ++l)
      if (!graph.line_edges[l].empty()) {
        std::vector<std::array<int, 2>> e;
        for (int i : graph.line_edges[l]) e.push_back(graph.edges[static_cast<std::size_t>(i)]);
        lines_.push_back({geometry.lines[l].refinement, std::move(e)});
      }
    for (std::size_t i = 0; i < geometry.points.size(); ++i)
      if (graph.point_vertex[i] >= 0) points_.push_back({geometry.points[i].refinement, graph.point_vertex[i]});
  }

  double operator()(const Point2& x, int cluster) const {
    const int own = graph_.clusters[static_cast<std::size_t>(cluster)].polygon;
    double h = INFINITY;
    for (std::size_t p = 0; p < polygon_r_.size(); ++p) {
      if (polygon_edges_[p].empty()) continue;
      const double d = static_cast<int>(p) == own ? 0.0 : distance_to_edges(x, polygon_edges_[p]);
      h = std::min(h, l_e_ * polygon_r_[p] + g_ * d);
    }
    for (const auto& [r, edges] : lines_) h = std::min(h, l_e_ * r + g_ * distance_to_edges(x, edges));
    for (const auto& [r, v] : points_) {
      const Point2& p = graph_.vertices[static_cast<std::size_t>(v)];
      h = std::min(h, l_e_ * r + g_ * std::hypot(x.x - p.x, x.y - p.y));
    }
    return h;
  }

 private:
  double distance_to_edges(const Point2& x, const std::vector<std::array<int, 2>>& edges) const {
    double d = INFINITY;
    for (const auto& e : edges)
      d = std::min(d, distance_to_segment(graph_.vertices[static_cast<std::size_t>(e[0])],
                                          graph_.vertices[static_cast<std::size_t>(e[1])], x));
    return d;
  }

  const CutGraph& graph_;
  double g_ = 0, l_e_ = 0;
  std::vector<double> polygon_r_;
  std::vector<std::vector<std::array<int, 2>>> polygon_edges_;
  std::vector<std::pair<double, std::vector<std::array<int, 2>>>> lines_;
  std::vector<std::pair<double, int>> points_;
};

Point2 lerp(const Point2& a, const Point2& b, double t) { return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)}; }

class HigherOrderMesh {
 public:
  HigherOrderMesh(const DelaunayMesh& d, const CutGraph& graph, ElementType type, int cluster_count)
      : d_(d), graph_(graph), order_(triangle_element(type).order) {
    for (std::size_t k = 0; k < d.subsegments.size(); ++k) {
      const int arc = graph.edge_arc[static_cast<std::size_t>(d.subsegment_segment[k])];
      if (arc >= 0) edge_arc_[{std::min(d.subsegments[k][0], d.subsegments[k][1]), std::max(d.subsegments[k][0], d.subsegments[k][1])}] = arc;
    }
    const TriangleElement& el = triangle_element(type);
    mesh_.element_type = type;
    mesh_.cluster_count = cluster_count;
    mesh_.nodes = d.vertices;
    mesh_.element_cluster = d.cluster;
    for (const auto& t : d.triangles) {
      std::vector<int> e(t.begin(), t.end());
      for (int k = 0; k < 3; ++k) {
        const std::vector<int> along = edge_nodes(t[static_cast<std::size_t>(k)], t[static_cast<std::size_t>((k + 1) % 3)]);
        e.insert(e.end(), along.begin() + 1, along.end() - 1);
      }
      for (std::size_t i = e.size(); i < static_cast<std::size_t>(el.nodes); ++i) {
        const auto& a = el.node_index[i];
        Point2 x{0, 0};
        for (int k = 0; k < 3; ++k) {
          const Point2& c = d.vertices[static_cast<std::size_t>(t[static_cast<std::size_t>(k)])];
          x.x += a[static_cast<std::size_t>(k)] * c.x / order_;
          x.y += a[static_cast<std::size_t>(k)] * c.y / order_;
        }
        const Point2 bend = edge_blending(e, a);
        e.push_back(static_cast<int>(mesh_.nodes.size()));
        mesh_.nodes.push_back({x.x + bend.x, x.y + bend.y});
      }
      mesh_.elements.push_back(std::move(e));
    }
  }

  std::vector<int> edge_nodes(int a, int b) {
    const int lo = std::min(a, b), hi = std::max(a, b);
    auto [it, fresh] = edge_first_.try_emplace({lo, hi}, static_cast<int>(mesh_.nodes.size()));
    if (fresh) {
      const auto arc = edge_arc_.find({lo, hi});
      for (int j = 1; j < order_; ++j) {
        const Point2& p = d_.vertices[static_cast<std::size_t>(lo)];
        const Point2& q = d_.vertices[static_cast<std::size_t>(hi)];
        const double t = static_cast<double>(j) / order_;
        mesh_.nodes.push_back(arc == edge_arc_.end() ? lerp(p, q, t)
                                                     : on_arc_between(graph_.arcs[static_cast<std::size_t>(arc->second)], p, q, t));
      }
    }
    std::vector<int> nodes{a};
    for (int j = 0; j < order_ - 1; ++j) nodes.push_back(it->second + (a < b ? j : order_ - 2 - j));
    nodes.push_back(b);
    return nodes;
  }

  Mesh& mesh() { return mesh_; }

  Point2 edge_blending(const std::vector<int>& element, const std::array<int, 3>& a) const {
    Point2 out{0, 0};
    for (int k = 0; k < 3; ++k) {
      const double Li = static_cast<double>(a[static_cast<std::size_t>(k)]) / order_;
      const double Lj = static_cast<double>(a[static_cast<std::size_t>((k + 1) % 3)]) / order_;
      if (Li <= 0 || Lj <= 0) continue;
      const int ci = element[static_cast<std::size_t>(k)], cj = element[static_cast<std::size_t>((k + 1) % 3)];
      if (arc_of(ci, cj) < 0) continue;
      const double t = Lj / (Li + Lj);
      const ShapeVector N = edge_shape(order_, 2 * t - 1);
      const Point2& pi = mesh_.nodes[static_cast<std::size_t>(ci)];
      const Point2& pj = mesh_.nodes[static_cast<std::size_t>(cj)];
      Point2 delta{0, 0};
      for (int j = 1; j < order_; ++j) {
        const Point2& x = mesh_.nodes[static_cast<std::size_t>(element[static_cast<std::size_t>(3 + k * (order_ - 1) + j - 1)])];
        const double s = static_cast<double>(j) / order_;
        delta.x += N(j) * (x.x - pi.x - s * (pj.x - pi.x));
        delta.y += N(j) * (x.y - pi.y - s * (pj.y - pi.y));
      }
      const double w = Li * Lj / (t * (1 - t));
      out.x += w * delta.x, out.y += w * delta.y;
    }
    return out;
  }

  int arc_of(int a, int b) const {
    const auto it = edge_arc_.find({std::min(a, b), std::max(a, b)});
    return it == edge_arc_.end() ? -1 : it->second;
  }

 private:
  static Point2 on_arc_between(const Arc& arc, const Point2& p, const Point2& q, double t) {
    const Point2& c = arc.centre;
    const double ux = p.x - c.x, uy = p.y - c.y, vx = q.x - c.x, vy = q.y - c.y;
    const double delta = std::atan2(ux * vy - uy * vx, ux * vx + uy * vy);
    const double alpha = std::atan2(uy, ux) + t * delta;
    const double r = std::hypot(ux, uy) + t * (std::hypot(vx, vy) - std::hypot(ux, uy));
    return {c.x + r * std::cos(alpha), c.y + r * std::sin(alpha)};
  }

  const DelaunayMesh& d_;
  const CutGraph& graph_;
  std::map<std::pair<int, int>, int> edge_arc_;
  int order_;
  Mesh mesh_;
  std::map<std::pair<int, int>, int> edge_first_;
};

double cross(const Point2& a, const Point2& b, const Point2& p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }

std::vector<Mesh::LineEdge> edges_on_line(const Geometry& geometry, const CutGraph& graph, const DelaunayMesh& d, int l,
                                          HigherOrderMesh& hom) {
  const GeometryLine& line = geometry.lines[static_cast<std::size_t>(l)];
  const std::set<int> kept(graph.line_edges[static_cast<std::size_t>(l)].begin(), graph.line_edges[static_cast<std::size_t>(l)].end());
  const bool curved = line.arc_angle != 0;
  const Arc arc = curved ? arc_from_chord(line.a, line.b, line.arc_angle, "ligne") : Arc{};
  const double dx = line.b.x - line.a.x, dy = line.b.y - line.a.y;
  auto along = [&](int v) {
    const Point2& p = d.vertices[static_cast<std::size_t>(v)];
    return curved ? arc_parameter(arc, p) : (p.x - line.a.x) * dx + (p.y - line.a.y) * dy;
  };
  std::vector<std::pair<double, Mesh::LineEdge>> found;
  for (std::size_t k = 0; k < d.subsegments.size(); ++k) {
    if (!kept.count(d.subsegment_segment[k])) continue;
    auto [a, b] = d.subsegments[k];
    if (along(a) > along(b)) std::swap(a, b);
    Mesh::LineEdge e;
    e.line = l;
    e.nodes = hom.edge_nodes(a, b);
    e.left = e.right = e.nodes;
    e.curved = hom.arc_of(a, b) >= 0;
    found.emplace_back(along(a), std::move(e));
  }
  std::sort(found.begin(), found.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
  std::vector<Mesh::LineEdge> out;
  for (auto& f : found) out.push_back(std::move(f.second));
  return out;
}

Point2 corner_centroid(const Mesh& mesh, const std::vector<int>& element) {
  Point2 c{0, 0};
  for (int k = 0; k < 3; ++k) {
    c.x += mesh.nodes[static_cast<std::size_t>(element[static_cast<std::size_t>(k)])].x / 3;
    c.y += mesh.nodes[static_cast<std::size_t>(element[static_cast<std::size_t>(k)])].y / 3;
  }
  return c;
}

struct InterfaceEdge {
  std::vector<int> nodes;
  bool side[2] = {false, false};
};

int copy_node(Mesh& mesh, int n) {
  mesh.nodes.push_back(mesh.nodes[static_cast<std::size_t>(n)]);
  return static_cast<int>(mesh.nodes.size()) - 1;
}

int side_of(const Mesh& mesh, int a, int b, const std::vector<int>& element) {
  return cross(mesh.nodes[static_cast<std::size_t>(a)], mesh.nodes[static_cast<std::size_t>(b)],
               corner_centroid(mesh, element)) > 0
             ? 0
             : 1;
}

bool has_corner(const std::vector<int>& element, int n) {
  return element[0] == n || element[1] == n || element[2] == n;
}

void double_inner_edge_nodes(const std::vector<InterfaceEdge>& edges, Mesh& mesh) {
  for (const InterfaceEdge& ie : edges)
    for (std::size_t j = 1; j + 1 < ie.nodes.size(); ++j)
      for (auto& element : mesh.elements)
        for (int& n : element)
          if (n == ie.nodes[j] && ie.side[side_of(mesh, ie.nodes.front(), ie.nodes.back(), element)])
            n = copy_node(mesh, ie.nodes[j]);
}

void double_corner_node(int v, const std::vector<InterfaceEdge>& edges, const std::set<std::pair<int, int>>& barriers,
                        const std::vector<std::vector<int>>& original, Mesh& mesh) {
  std::vector<int> around;
  for (std::size_t e = 0; e < original.size(); ++e)
    if (has_corner(original[e], v)) around.push_back(static_cast<int>(e));
  std::vector<int> sector(around.size());
  for (std::size_t i = 0; i < around.size(); ++i) sector[i] = static_cast<int>(i);
  auto root = [&](int i) {
    while (sector[static_cast<std::size_t>(i)] != i) i = sector[static_cast<std::size_t>(i)];
    return i;
  };
  for (std::size_t i = 0; i < around.size(); ++i)
    for (std::size_t j = i + 1; j < around.size(); ++j)
      for (int k = 0; k < 3; ++k) {
        const int w = original[static_cast<std::size_t>(around[i])][static_cast<std::size_t>(k)];
        if (w == v || !has_corner(original[static_cast<std::size_t>(around[j])], w)) continue;
        if (!barriers.count({std::min(v, w), std::max(v, w)})) sector[static_cast<std::size_t>(root(static_cast<int>(j)))] = root(static_cast<int>(i));
      }
  std::set<int> roots, marked;
  for (std::size_t i = 0; i < around.size(); ++i) roots.insert(root(static_cast<int>(i)));
  bool on_boundary = false;
  for (const InterfaceEdge& ie : edges) {
    if (ie.nodes.front() != v && ie.nodes.back() != v) continue;
    const int w = ie.nodes.front() == v ? ie.nodes.back() : ie.nodes.front();
    const auto beside = std::count_if(around.begin(), around.end(),
                                      [&](int e) { return has_corner(original[static_cast<std::size_t>(e)], w); });
    for (std::size_t i = 0; i < around.size(); ++i) {
      const auto& element = original[static_cast<std::size_t>(around[i])];
      if (has_corner(element, w) && ie.side[side_of(mesh, ie.nodes.front(), ie.nodes.back(), element)])
        marked.insert(root(static_cast<int>(i))), on_boundary = on_boundary || beside == 1;
    }
  }
  if (roots.size() < 2 && !on_boundary) return;
  for (int r : marked) {
    const int c = copy_node(mesh, v);
    for (std::size_t i = 0; i < around.size(); ++i)
      if (root(static_cast<int>(i)) == r)
        for (int& n : mesh.elements[static_cast<std::size_t>(around[i])])
          if (n == v) n = c;
  }
}

void double_interface_nodes(const Geometry& geometry, Mesh& mesh) {
  std::vector<InterfaceEdge> edges;
  std::set<std::pair<int, int>> barriers;
  std::set<int> corners;
  for (const Mesh::LineEdge& e : mesh.line_edges) {
    const GeometryLine& line = geometry.lines[static_cast<std::size_t>(e.line)];
    if (!line.interface_left && !line.interface_right) continue;
    InterfaceEdge ie;
    ie.nodes = e.nodes;
    ie.side[0] = line.interface_left, ie.side[1] = line.interface_right;
    const int a = e.nodes.front(), b = e.nodes.back();
    barriers.insert({std::min(a, b), std::max(a, b)});
    corners.insert(a), corners.insert(b);
    edges.push_back(std::move(ie));
  }
  double_inner_edge_nodes(edges, mesh);
  const std::vector<std::vector<int>> original = mesh.elements;
  for (int v : corners) double_corner_node(v, edges, barriers, original, mesh);
}

void attach_line_edge_sides(const std::vector<int>& origin, Mesh& mesh) {
  const TriangleElement& el = triangle_element(mesh.element_type);
  std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> edges;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e)
    for (int k = 0; k < 3; ++k) {
      const int a = origin[static_cast<std::size_t>(mesh.elements[e][static_cast<std::size_t>(k)])];
      const int b = origin[static_cast<std::size_t>(mesh.elements[e][static_cast<std::size_t>((k + 1) % 3)])];
      edges[{std::min(a, b), std::max(a, b)}].emplace_back(static_cast<int>(e), k);
    }
  for (Mesh::LineEdge& le : mesh.line_edges) {
    const int a = le.nodes.front(), b = le.nodes.back();
    const Point2& pa = mesh.nodes[static_cast<std::size_t>(a)];
    const Point2& pb = mesh.nodes[static_cast<std::size_t>(b)];
    for (const auto& [e, k] : edges[{std::min(a, b), std::max(a, b)}]) {
      const auto& element = mesh.elements[static_cast<std::size_t>(e)];
      std::vector<int> nodes;
      for (int local : triangle_edge_nodes(el, k)) nodes.push_back(element[static_cast<std::size_t>(local)]);
      if (origin[static_cast<std::size_t>(nodes.front())] != a) std::reverse(nodes.begin(), nodes.end());
      (cross(pa, pb, corner_centroid(mesh, element)) > 0 ? le.left : le.right) = std::move(nodes);
    }
  }
}

void add_lines_and_points(const Geometry& geometry, const CutGraph& graph, const DelaunayMesh& d, HigherOrderMesh& hom) {
  for (std::size_t l = 0; l < geometry.lines.size(); ++l)
    for (Mesh::LineEdge& e : edges_on_line(geometry, graph, d, static_cast<int>(l), hom))
      hom.mesh().line_edges.push_back(std::move(e));
  Mesh& mesh = hom.mesh();
  const std::size_t original_count = mesh.nodes.size();
  double_interface_nodes(geometry, mesh);
  std::vector<int> origin(mesh.nodes.size());
  for (std::size_t n = 0; n < original_count; ++n) origin[n] = static_cast<int>(n);
  std::map<std::pair<double, double>, int> at;
  for (const Mesh::LineEdge& e : mesh.line_edges)
    for (int n : e.nodes) at[{mesh.nodes[static_cast<std::size_t>(n)].x, mesh.nodes[static_cast<std::size_t>(n)].y}] = n;
  for (std::size_t n = original_count; n < mesh.nodes.size(); ++n)
    origin[n] = at.at({mesh.nodes[n].x, mesh.nodes[n].y});
  attach_line_edge_sides(origin, mesh);
  mesh.point_nodes = graph.point_vertex;
}

void checkpoint(const MeshOptions& o, double fraction) {
  if (o.on_progress && !o.on_progress(fraction)) throw Error("maillage interrompu");
}

double estimated_triangles(const Partition& partition, const SizeFunction& size) {
  double n = 0;
  for (std::size_t c = 0; c < partition.clusters.size(); ++c) {
    const double h = size(partition.clusters[c].interior, static_cast<int>(c));
    n += partition.clusters[c].area / (kEquilateralArea * h * h);
  }
  return std::max(n, 1.0);
}

}

MeshReport mesh_report(const Mesh& mesh, double min_angle) {
  MeshReport r;
  r.quality_histogram.assign(kQualityClasses, 0);
  r.min_angle = mesh.elements.empty() ? 0.0 : 180.0;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    Point2 c[3];
    for (int k = 0; k < 3; ++k) c[k] = mesh.nodes[static_cast<std::size_t>(mesh.elements[e][static_cast<std::size_t>(k)])];
    double l[3];
    for (int k = 0; k < 3; ++k) l[k] = std::hypot(c[(k + 2) % 3].x - c[(k + 1) % 3].x, c[(k + 2) % 3].y - c[(k + 1) % 3].y);
    const double area = std::fabs((c[1].x - c[0].x) * (c[2].y - c[0].y) - (c[2].x - c[0].x) * (c[1].y - c[0].y)) / 2;
    const double perimeter = l[0] + l[1] + l[2];
    r.quality.push_back(area > 0 ? 16 * area * area / (perimeter * l[0] * l[1] * l[2]) : 0.0);
    ++r.quality_histogram[static_cast<std::size_t>(
        std::clamp(static_cast<int>(r.quality.back() * kQualityClasses), 0, kQualityClasses - 1))];
    double smallest = 180.0;
    for (int k = 0; k < 3; ++k) {
      const double b = l[(k + 1) % 3], cc = l[(k + 2) % 3];
      const double cosine = std::clamp((b * b + cc * cc - l[k] * l[k]) / (2 * b * cc), -1.0, 1.0);
      smallest = std::min(smallest, std::acos(cosine) * 180 / kPi);
    }
    r.min_angle = std::min(r.min_angle, smallest);
    if (smallest < min_angle) r.small_angle_elements.push_back(static_cast<int>(e));
  }
  return r;
}

GeometryMesh mesh_geometry(const Geometry& geometry, const MeshOptions& options) {
  validate(options);
  checkpoint(options, 0);
  const CutGraph graph = cut_graph(geometry);
  DelaunayInput input;
  input.vertices = graph.vertices;
  input.segments = graph.edges;
  input.region_of = [&graph](const Point2& p) { return cluster_containing(graph, p); };
  input.place_on_segment = [&graph](int s, const Point2& x) {
    const int arc = graph.edge_arc[static_cast<std::size_t>(s)];
    return arc < 0 ? x : arc_projection(graph.arcs[static_cast<std::size_t>(arc)], x);
  };
  const SizeFunction size(geometry, graph, options);
  RefinementOptions refinement;
  refinement.min_angle = options.min_angle;
  refinement.max_elements = options.max_elements;
  refinement.size = [&size](const Point2& x, int cluster) { return size(x, cluster); };
  GeometryMesh out;
  out.partition = partition_of(graph);
  if (options.on_progress) {
    const double expected = estimated_triangles(out.partition, size);
    refinement.on_insert = [&options, expected, calls = 0](int triangles) mutable {
      if (++calls % kProgressInterval != 0) return;
      const double done = std::min(1.0, triangles / expected);
      checkpoint(options, kTriangulatedFraction + (kRefinedFraction - kTriangulatedFraction) * done);
    };
  }
  checkpoint(options, kTriangulatedFraction / 2);
  const DelaunayMesh d = refined_delaunay(input, refinement);
  checkpoint(options, kRefinedFraction);
  HigherOrderMesh hom(d, graph, options.element_type, static_cast<int>(graph.clusters.size()));
  add_lines_and_points(geometry, graph, d, hom);
  out.mesh = std::move(hom.mesh());
  out.report = mesh_report(out.mesh, options.min_angle);
  checkpoint(options, 1);
  return out;
}

}
