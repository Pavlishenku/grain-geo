#pragma once

#include "point.h"

namespace grain::geo {

constexpr double kMaxArcChordAngle = 10.0;

struct Arc {
  Point2 centre;
  double radius = 0;
  double start = 0;
  double sweep = 0;
};

Arc arc_from_chord(const Point2& a, const Point2& b, double angle_degrees, const char* who);

Point2 arc_point(const Arc& arc, double s);

double arc_parameter(const Arc& arc, const Point2& p);

Point2 arc_projection(const Arc& arc, const Point2& p);

bool on_arc(const Arc& arc, const Point2& p, double tol);

Point2 arc_tangent(const Arc& arc, const Point2& p);

int arc_chord_count(const Arc& arc);

}
