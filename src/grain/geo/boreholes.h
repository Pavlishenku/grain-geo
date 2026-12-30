#pragma once
#include <optional>
#include <vector>

#include "geometry.h"
#include "project.h"

namespace grain::geo {

struct Borehole {
  double x = 0;
  std::vector<double> tops;
  std::optional<double> phreatic;
};

struct Stratigraphy {
  std::vector<Borehole> boreholes;
  double x_min = 0, x_max = 0;
  double y_base = 0;
};

std::vector<std::vector<SoilPolygon>> layer_polygons(const Stratigraphy& s);

PhreaticLevel borehole_phreatic_level(const Stratigraphy& s);

}
