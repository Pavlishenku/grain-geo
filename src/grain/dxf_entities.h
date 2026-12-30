#pragma once
#include <string>
#include <vector>

namespace grain {

enum class DxfKind { Polyline, Line, Arc, Circle, Point };

struct DxfPoint {
  double x = 0, y = 0;
};

struct DxfEntity {
  DxfKind kind = DxfKind::Polyline;
  std::string layer;
  std::vector<DxfPoint> points;
  std::vector<double> bulges;
  int flags = 0;
  double radius = 0;
  double start_angle = 0, end_angle = 0;
};

struct DxfEntities {
  std::vector<DxfEntity> entities;
  std::vector<std::string> skipped;
};

DxfEntities read_dxf_entities(const std::string& text);

std::string read_dxf_file(const std::string& path);

}
