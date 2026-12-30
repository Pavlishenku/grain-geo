#include "grain/geo/mesh_edges.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "grain/geo/triangle_element.h"

namespace grain::geo {

std::vector<std::pair<Edge, int>> active_edges(const Mesh& mesh, const std::vector<bool>& active) {
  const TriangleElement& el = triangle_element(mesh.element_type);
  std::map<std::pair<int, int>, std::pair<Edge, int>> edges;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!active[e]) continue;
    const auto& n = mesh.elements[e];
    for (int k = 0; k < 3; ++k) {
      Edge ed;
      for (int local : triangle_edge_nodes(el, k)) ed.nodes.push_back(n[static_cast<std::size_t>(local)]);
      auto [it, fresh] = edges.try_emplace({std::min(ed.a(), ed.b()), std::max(ed.a(), ed.b())}, ed, 0);
      ++it->second.second;
    }
  }
  std::vector<std::pair<Edge, int>> out;
  for (auto& [key, v] : edges) out.push_back(v);
  return out;
}

std::vector<Edge> load_edges(const Mesh& mesh, const std::vector<bool>& active, const std::vector<bool>& node_active) {
  const auto ends = [](const std::vector<int>& nodes) { return std::minmax(nodes.front(), nodes.back()); };
  const auto elements_edges = active_edges(mesh, active);
  std::set<std::pair<int, int>> of_elements, on_lines;
  for (const auto& [edge, count] : elements_edges) of_elements.insert(ends(edge.nodes));
  std::vector<Edge> out;
  for (const Mesh::LineEdge& le : mesh.line_edges) {
    const bool held = std::all_of(le.nodes.begin(), le.nodes.end(),
                                  [&](int n) { return node_active[static_cast<std::size_t>(n)]; });
    const bool seen = on_lines.count(ends(le.nodes)) > 0;
    for (const std::vector<int>* face : {&le.nodes, &le.left, &le.right}) on_lines.insert(ends(*face));
    if (seen) continue;
    if (held) out.push_back(Edge{le.nodes});
    else if (of_elements.count(ends(le.left)) > 0) out.push_back(Edge{le.left});
    else if (of_elements.count(ends(le.right)) > 0) out.push_back(Edge{le.right});
  }
  for (const auto& [edge, count] : elements_edges)
    if (on_lines.count(ends(edge.nodes)) == 0) out.push_back(edge);
  return out;
}

bool on_segment(const Point2& a, const Point2& b, const Point2& x, double tol) {
  const double dx = b.x - a.x, dy = b.y - a.y, L2 = dx * dx + dy * dy;
  const double t = ((x.x - a.x) * dx + (x.y - a.y) * dy) / L2;
  const double dist = std::fabs((x.x - a.x) * dy - (x.y - a.y) * dx) / std::sqrt(L2);
  const double L = std::sqrt(L2);
  return dist <= tol && t >= -tol / L && t <= 1 + tol / L;
}

LineSupport::LineSupport(const Point2& a, const Point2& b, double arc_angle, const std::string& who) : a_(a), b_(b) {
  if (arc_angle != 0) arc_ = arc_from_chord(a, b, arc_angle, who.c_str());
}

bool LineSupport::contains(const Point2& x, double tol) const {
  return arc_ ? on_arc(*arc_, x, tol) : on_segment(a_, b_, x, tol);
}

bool LineSupport::contains(const Mesh& mesh, const Edge& edge, double tol) const {
  return std::all_of(edge.nodes.begin(), edge.nodes.end(),
                     [&](int n) { return contains(mesh.nodes[static_cast<std::size_t>(n)], tol); });
}

double LineSupport::parameter(const Point2& x) const {
  if (arc_) return arc_parameter(*arc_, x);
  const double dx = b_.x - a_.x, dy = b_.y - a_.y;
  return ((x.x - a_.x) * dx + (x.y - a_.y) * dy) / (dx * dx + dy * dy);
}

Point2 LineSupport::tangent(const Point2& x) const {
  if (arc_) return arc_tangent(*arc_, x);
  const double dx = b_.x - a_.x, dy = b_.y - a_.y, L = std::hypot(dx, dy);
  return {dx / L, dy / L};
}

}
