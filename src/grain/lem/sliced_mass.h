#pragma once
#include <optional>
#include <vector>

#include "grain/geo/mesh_locator.h"
#include "grain/lem/soil_columns.h"

namespace grain::lem {

struct Load {
  double fx = 0, fy = 0;
  Point2 at;
};

struct Slice {
  Point2 base_left, base_right;
  double top_left = 0, top_right = 0;
  int material = -1;
  SoilWeight soil;
  std::vector<Load> loads;
  std::vector<Load> mobilised;
  double u = 0;
  Point2 middle() const { return {(base_left.x + base_right.x) / 2, (base_left.y + base_right.y) / 2}; }
};

struct SlicedMass {
  std::vector<Slice> slices;
  double weight() const;
};

struct PreparedSlope {
  explicit PreparedSlope(const SlopeModel& m);
  PreparedSlope(const PreparedSlope&) = delete;
  PreparedSlope& operator=(const PreparedSlope&) = delete;
  SlopeModel model;
  SoilColumns columns;
  std::optional<geo::MeshLocator> pore_field;
};

struct Cut {
  int slices = 50;
  std::optional<Direction> cracked;
  std::vector<double> abscissae;
};

SlicedMass slice_mass(const PreparedSlope& slope, const SlipSurface& surface, const Cut& cut);

double pore_pressure(const PreparedSlope& slope, const SlopeMaterial& material, const Point2& p);

}
