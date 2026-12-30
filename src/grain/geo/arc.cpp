#include "grain/geo/arc.h"

#include <cmath>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {
constexpr double kFullTurn = 360.0;
constexpr double kDegree = kPi / 180;
}

Arc arc_from_chord(const Point2& a, const Point2& b, double angle_degrees, const char* who) {
  const double c = std::hypot(b.x - a.x, b.y - a.y);
  if (!(c > 0)) throw Error(std::string(who) + " : arc de corde nulle");
  if (!std::isfinite(angle_degrees) || !(std::fabs(angle_degrees) > 0) || !(std::fabs(angle_degrees) < kFullTurn))
    throw Error(std::string(who) + " : angle d'arc hors de ]0, 360[ degrés en valeur absolue");
  const double theta = angle_degrees * kDegree;
  const double tx = (b.x - a.x) / c, ty = (b.y - a.y) / c;
  const double d = c / (2 * std::tan(theta / 2));
  Arc arc;
  arc.centre = {(a.x + b.x) / 2 - ty * d, (a.y + b.y) / 2 + tx * d};
  arc.radius = c / (2 * std::fabs(std::sin(theta / 2)));
  arc.start = std::atan2(a.y - arc.centre.y, a.x - arc.centre.x);
  arc.sweep = theta;
  return arc;
}

Point2 arc_point(const Arc& arc, double s) {
  const double alpha = arc.start + s * arc.sweep;
  return {arc.centre.x + arc.radius * std::cos(alpha), arc.centre.y + arc.radius * std::sin(alpha)};
}

double arc_parameter(const Arc& arc, const Point2& p) {
  const double phi = std::atan2(p.y - arc.centre.y, p.x - arc.centre.x);
  double d = std::remainder((arc.sweep > 0 ? 1 : -1) * (phi - arc.start), 2 * kPi);
  if (d < 0) d += 2 * kPi;
  const double span = std::fabs(arc.sweep);
  if (d > span + (2 * kPi - span) / 2) d -= 2 * kPi;
  return d / span;
}

Point2 arc_projection(const Arc& arc, const Point2& p) {
  const double r = std::hypot(p.x - arc.centre.x, p.y - arc.centre.y);
  if (!(r > 0)) return arc_point(arc, 0);
  return {arc.centre.x + arc.radius * (p.x - arc.centre.x) / r, arc.centre.y + arc.radius * (p.y - arc.centre.y) / r};
}

bool on_arc(const Arc& arc, const Point2& p, double tol) {
  const double r = std::hypot(p.x - arc.centre.x, p.y - arc.centre.y);
  if (std::fabs(r - arc.radius) > tol) return false;
  const double length = arc.radius * std::fabs(arc.sweep);
  const double s = arc_parameter(arc, p);
  return s * length >= -tol && (s - 1) * length <= tol;
}

Point2 arc_tangent(const Arc& arc, const Point2& p) {
  const double phi = std::atan2(p.y - arc.centre.y, p.x - arc.centre.x);
  const double sign = arc.sweep > 0 ? 1.0 : -1.0;
  return {-sign * std::sin(phi), sign * std::cos(phi)};
}

int arc_chord_count(const Arc& arc) {
  return static_cast<int>(std::ceil(std::fabs(arc.sweep) / (kMaxArcChordAngle * kDegree) - 1e-12));
}

}
