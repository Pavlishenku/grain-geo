#pragma once
#include <array>
#include <functional>
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

struct DelaunayInput {
  std::vector<Point2> vertices;
  std::vector<std::array<int, 2>> segments;
  std::function<int(const Point2&)> region_of;
  std::function<Point2(int s, const Point2& x)> place_on_segment;
};

struct RefinementOptions {
  double min_angle = 25.0;
  std::function<double(const Point2&, int cluster)> size;
  int max_elements = 200000;
  std::function<void(int triangles)> on_insert;
};

struct DelaunayMesh {
  std::vector<Point2> vertices;
  std::vector<std::array<int, 3>> triangles;
  std::vector<int> cluster;
  std::vector<std::array<int, 2>> subsegments;
  std::vector<int> subsegment_segment;
};

DelaunayMesh refined_delaunay(const DelaunayInput& input, const RefinementOptions& options);

}
