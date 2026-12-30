#pragma once
#include <array>
#include <vector>

#include "grain/geo/geometry.h"

namespace grain::geo {

struct CutGraph {
  double model_size = 0;
  double tolerance = 0;
  std::vector<Point2> vertices;
  std::vector<std::array<int, 2>> edges;
  std::vector<std::vector<int>> line_edges;
  std::vector<Arc> arcs;
  std::vector<int> edge_arc;
  std::vector<int> point_vertex;
  struct Face {
    std::vector<std::vector<int>> loops;
    int polygon = -1;
    double area = 0;
    Point2 interior;
  };
  std::vector<Face> clusters;
};

CutGraph cut_graph(const Geometry& geometry);

Partition partition_of(const CutGraph& graph);

int cluster_containing(const CutGraph& graph, const Point2& p);

}
