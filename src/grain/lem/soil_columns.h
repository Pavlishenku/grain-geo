#pragma once
#include <vector>

#include "grain/lem/slope.h"

namespace grain::lem {

struct Line {
  double slope = 0, intercept = 0;
  double at(double x) const { return slope * x + intercept; }
};
Line line_through(const Point2& a, const Point2& b);

struct Layer {
  Line bottom, top;
  int material = -1;
  bool saturated = false;
};

struct Slab {
  double x0 = 0, x1 = 0;
  std::vector<Layer> layers;
  const Line& ground() const { return layers.back().top; }
};

struct HalfPlane {
  Point2 point, normal;
};

struct SoilWeight {
  double weight = 0;
  Point2 centroid;
  double area = 0;
};

struct SegmentPiece {
  Point2 a, b;
  int material = -1;
};

class SoilColumns {
 public:
  explicit SoilColumns(const SlopeModel& model);

  const std::vector<Slab>& slabs() const { return slabs_; }
  double x_min() const { return slabs_.front().x0; }
  double x_max() const { return slabs_.back().x1; }
  double tolerance() const { return tolerance_; }
  std::size_t slab_at(double x, bool from_left = false) const;
  int material_at(std::size_t slab, double x, double y) const;
  double bedrock(std::size_t slab, double x, const std::vector<SlopeMaterial>& materials) const;
  double water_level(double x) const;
  SoilWeight weigh(double x0, double x1, const std::vector<HalfPlane>& region,
                   const std::vector<SlopeMaterial>& materials) const;
  double overburden(double x, double y, const std::vector<SlopeMaterial>& materials) const;
  std::vector<SegmentPiece> cut(const Point2& a, const Point2& b) const;

 private:
  std::vector<Slab> slabs_;
  std::vector<Point2> level_;
  double tolerance_ = 0;
};

}
