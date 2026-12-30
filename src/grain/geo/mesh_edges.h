#pragma once
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "grain/geo/arc.h"
#include "grain/geo/project.h"

namespace grain::geo {

struct Edge {
  std::vector<int> nodes;
  int a() const { return nodes.front(); }
  int b() const { return nodes.back(); }
};

std::vector<std::pair<Edge, int>> active_edges(const Mesh& mesh, const std::vector<bool>& active);

std::vector<Edge> load_edges(const Mesh& mesh, const std::vector<bool>& active, const std::vector<bool>& node_active);

bool on_segment(const Point2& a, const Point2& b, const Point2& x, double tol);

class LineSupport {
 public:
  LineSupport(const Point2& a, const Point2& b, double arc_angle, const std::string& who);
  bool contains(const Point2& x, double tol) const;
  bool contains(const Mesh& mesh, const Edge& edge, double tol) const;
  double parameter(const Point2& x) const;
  Point2 tangent(const Point2& x) const;

 private:
  Point2 a_, b_;
  std::optional<Arc> arc_;
};

}
