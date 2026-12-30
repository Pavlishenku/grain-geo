#pragma once
#include <vector>

#include "point.h"

namespace grain::geo {

struct TunnelSegment {
  enum class Kind { Line, Arc };
  Kind kind = Kind::Arc;
  double length = 0;
  double radius = 0;
  double angle = 0;
  double turn = 0;
};

struct TunnelDivider {
  Point2 a, b;
};

struct RadialBolts {
  int count = 0;
  double length = 0;
  double from = 0, to = 180;
};

struct TunnelSection {
  enum class Symmetry { None, Mirrored, HalfModel };
  Point2 origin;
  Point2 start;
  double start_direction = 180;
  std::vector<TunnelSegment> segments;
  Symmetry symmetry = Symmetry::None;
  double lining_thickness = 0;
  std::vector<TunnelDivider> dividers;
  std::vector<RadialBolts> bolts;
  double refinement = 1.0;
};

struct TunnelSide {
  Point2 a, b;
  double arc_angle = 0;
  bool on_axis = false;
};
struct TunnelDividerPart {
  Point2 a, b;
  int divider = -1;
};
struct TunnelBolt {
  Point2 head, foot;
  int row = -1;
};

struct TunnelLayout {
  std::vector<TunnelSide> contour;
  std::vector<TunnelSide> intrados;
  std::vector<TunnelDividerPart> dividers;
  std::vector<TunnelBolt> bolts;
  double area = 0;
  double inner_area = 0;
  double lining_length = 0;
  double y_min = 0, y_max = 0;
};

TunnelLayout tunnel_layout(const TunnelSection& section);

TunnelSegment tunnel_closing_arc(const TunnelSection& section);

bool inside_contour(const std::vector<TunnelSide>& contour, const Point2& p);

}
