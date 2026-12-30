#pragma once
#include <string>
#include <vector>

#include "geometry.h"

namespace grain::geo {

struct DxfGeometry {
  Geometry geometry;
  std::vector<std::string> polygon_layers, line_layers, point_layers;
  std::vector<std::string> skipped;
};

DxfGeometry geometry_from_dxf(const std::string& text, double scale = 1.0);

}
