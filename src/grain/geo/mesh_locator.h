#pragma once
#include <vector>

#include "grain/geo/project.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

struct MeshPoint {
  int element = -1;
  double xi = 0, eta = 0;
};

MeshPoint natural_point(const Mesh& mesh, int element, const Point2& x, double* outside = nullptr);

class MeshLocator {
 public:
  explicit MeshLocator(const Mesh& mesh);
  MeshPoint locate(const Point2& x, int hint = -1) const;
  double interpolate(const std::vector<double>& nodal, const Point2& x, int hint = -1) const;

 private:
  std::vector<int> cell_range(double lo, double hi, double origin, double size, int count) const;

  const Mesh& mesh_;
  const TriangleElement& element_;
  double x0_ = 0, y0_ = 0, dx_ = 1, dy_ = 1;
  int nx_ = 1, ny_ = 1;
  std::vector<std::vector<int>> cells_;
};

}
