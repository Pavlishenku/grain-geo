#pragma once
#include <optional>
#include <vector>

#include "grain/geo/mesh_locator.h"
#include "grain/geo/project.h"

namespace grain::geo {

class PoreWater {
 public:
  PoreWater(const Project& project, const Phase& water);
  bool dry() const { return !field_ && level_.points.empty(); }
  double pressure(const Point2& x, int hint = -1) const;
  double pressure_at(int element, const ShapeVector& N, const Point2& x) const;
  double suction_at(int element, const ShapeVector& N, const Point2& x) const;
  bool saturated(const Point2& x, int hint = -1) const;
  std::optional<double> saturation_change(double x, double y0, double y1, int hint) const;

 private:
  double raw(const Point2& x, int hint) const;
  double raw_at(int element, const ShapeVector& N) const;

  PhreaticLevel level_;
  double gamma_w_ = 0;
  const Mesh* mesh_ = nullptr;
  const std::vector<double>* field_ = nullptr;
  std::optional<MeshLocator> locator_;
};

}
