#include "tunnel_section.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "../core.h"
#include "arc.h"

namespace grain::geo {
namespace {

constexpr double kDegree = kPi / 180;
constexpr double kFullTurn = 360;
constexpr double kSamePoint = 1e-9;
constexpr double kClosingGap = 1e-6;
constexpr double kParallel = 1e-9;

Point2 operator+(Point2 a, Point2 b) { return {a.x + b.x, a.y + b.y}; }
Point2 operator-(Point2 a, Point2 b) { return {a.x - b.x, a.y - b.y}; }
Point2 operator*(double s, Point2 a) { return {s * a.x, s * a.y}; }
double dot(Point2 a, Point2 b) { return a.x * b.x + a.y * b.y; }
double cross(Point2 a, Point2 b) { return a.x * b.y - a.y * b.x; }
double norm(Point2 a) { return std::hypot(a.x, a.y); }
Point2 unit(Point2 a) { return (1 / norm(a)) * a; }
Point2 left_of(Point2 t) { return {-t.y, t.x}; }
Point2 direction(double degrees) { return {std::cos(degrees * kDegree), std::sin(degrees * kDegree)}; }
Point2 rotated(Point2 v, double degrees) {
  const Point2 u = direction(degrees);
  return {u.x * v.x - u.y * v.y, u.y * v.x + u.x * v.y};
}

std::string number(double v) {
  char text[32];
  std::snprintf(text, sizeof text, "%.4g", v);
  return text;
}
[[noreturn]] void refuse(const std::string& what) { throw Error("section de tunnel : " + what); }

using Sides = std::vector<TunnelSide>;

bool curved(const TunnelSide& s) { return s.arc_angle != 0; }
Arc arc_of(const TunnelSide& s) { return arc_from_chord(s.a, s.b, s.arc_angle, "section de tunnel"); }
Point2 tangent_at(const TunnelSide& s, Point2 p) { return curved(s) ? arc_tangent(arc_of(s), p) : unit(s.b - s.a); }
double length_of(const TunnelSide& s) {
  if (!curved(s)) return norm(s.b - s.a);
  const Arc arc = arc_of(s);
  return arc.radius * std::fabs(arc.sweep);
}
TunnelSide reversed(const TunnelSide& s) { return {s.b, s.a, -s.arc_angle, s.on_axis}; }

double size_of(const Sides& sides) {
  double x0 = sides[0].a.x, x1 = x0, y0 = sides[0].a.y, y1 = y0;
  for (const TunnelSide& s : sides)
    for (const Point2& p : {s.a, s.b}) {
      x0 = std::min(x0, p.x), x1 = std::max(x1, p.x);
      y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
    }
  return std::hypot(x1 - x0, y1 - y0);
}

double signed_area(const Sides& sides) {
  double area = 0;
  for (const TunnelSide& s : sides) {
    area += cross(s.a, s.b) / 2;
    if (!curved(s)) continue;
    const Arc arc = arc_of(s);
    area += arc.radius * arc.radius * (arc.sweep - std::sin(arc.sweep)) / 2;
  }
  return area;
}

struct Chain {
  Sides sides;
  Point2 end, tangent;
};

Chain chain_of(const TunnelSection& section) {
  if (section.segments.empty()) refuse("aucun segment");
  Chain c;
  c.end = section.start;
  c.tangent = direction(section.start_direction);
  for (std::size_t k = 0; k < section.segments.size(); ++k) {
    const TunnelSegment& g = section.segments[k];
    const std::string who = "segment " + std::to_string(k + 1);
    c.tangent = rotated(c.tangent, g.turn);
    const Point2 a = c.end;
    if (g.kind == TunnelSegment::Kind::Line) {
      if (!(g.length > 0) || !std::isfinite(g.length)) refuse(who + ", longueur strictement positive attendue");
      c.end = a + g.length * c.tangent;
      c.sides.push_back({a, c.end, 0});
      continue;
    }
    if (!(g.radius > 0) || !std::isfinite(g.radius)) refuse(who + ", rayon strictement positif attendu");
    if (!(std::fabs(g.angle) > 0 && std::fabs(g.angle) < kFullTurn))
      refuse(who + ", angle d'arc non nul et inférieur à 360° en valeur absolue attendu (un cercle : deux arcs)");
    const Point2 centre = a + std::copysign(g.radius, g.angle) * left_of(c.tangent);
    c.end = centre + rotated(a - centre, g.angle);
    c.tangent = rotated(c.tangent, g.angle);
    c.sides.push_back({a, c.end, g.angle});
  }
  return c;
}

std::pair<double, double> extent(const TunnelSide& s, Point2 u) {
  double lo = std::min(dot(s.a, u), dot(s.b, u)), hi = std::max(dot(s.a, u), dot(s.b, u));
  if (curved(s)) {
    const Arc arc = arc_of(s);
    for (const double way : {-1.0, 1.0}) {
      const Point2 p = arc.centre + way * arc.radius * u;
      const double at = arc_parameter(arc, p);
      if (at > 0 && at < 1) lo = std::min(lo, dot(p, u)), hi = std::max(hi, dot(p, u));
    }
  }
  return {lo, hi};
}
std::pair<double, double> extent(const Sides& sides, Point2 u) {
  auto [lo, hi] = extent(sides[0], u);
  for (const TunnelSide& s : sides) {
    const auto [a, b] = extent(s, u);
    lo = std::min(lo, a), hi = std::max(hi, b);
  }
  return {lo, hi};
}

Sides closed_contour(const TunnelSection& section) {
  Sides sides = chain_of(section).sides;
  const double size = size_of(sides), gap = kClosingGap * size;
  if (section.symmetry == TunnelSection::Symmetry::None) {
    const Point2 open = sides.back().b - sides.front().a;
    if (norm(open) > gap)
      refuse("le contour ne se ferme pas, écart (" + number(open.x) + " ; " + number(open.y) + ") m entre la fin et le départ");
    sides.back().b = sides.front().a;
  } else {
    if (std::fabs(sides.front().a.x) > gap) refuse("le départ doit être sur l'axe de symétrie x = 0");
    if (std::fabs(sides.back().b.x) > gap)
      refuse("le dernier segment finit à " + number(sides.back().b.x) + " m de l'axe de symétrie x = 0");
    sides.front().a.x = sides.back().b.x = 0;
    const auto [lo, hi] = extent(sides, {1, 0});
    if (std::min(-lo, hi) > gap) refuse("le contour traverse l'axe de symétrie x = 0");
    if (section.symmetry == TunnelSection::Symmetry::HalfModel) {
      sides.push_back({sides.back().b, sides.front().a, 0, true});
    } else {
      for (std::size_t k = sides.size(); k-- > 0;) {
        const TunnelSide s = sides[k];
        sides.push_back({{-s.b.x, s.b.y}, {-s.a.x, s.a.y}, s.arc_angle});
      }
    }
  }
  const double area = signed_area(sides);
  if (!(std::fabs(area) > kSamePoint * size * size)) refuse("l'aire du contour est nulle");
  if (area < 0) {
    std::reverse(sides.begin(), sides.end());
    for (TunnelSide& s : sides) s = reversed(s);
  }
  return sides;
}

struct Carrier {
  bool circle = false;
  Point2 at, along;
  Point2 centre;
  double radius = 0;
};

Carrier carrier_of(const TunnelSide& s, double d) {
  Carrier c;
  if (!curved(s)) {
    c.along = unit(s.b - s.a);
    c.at = s.a + d * left_of(c.along);
    return c;
  }
  const Arc arc = arc_of(s);
  c.circle = true, c.centre = arc.centre;
  c.radius = arc.radius - std::copysign(d, arc.sweep);
  if (!(c.radius > 0)) refuse("le revêtement de " + number(d) + " m est plus épais que le rayon " + number(arc.radius) + " m d'un arc");
  return c;
}

std::vector<Point2> line_circle(Point2 at, Point2 along, Point2 centre, double radius) {
  const double foot = dot(centre - at, along);
  const Point2 h = at + foot * along;
  const double half2 = radius * radius - dot(h - centre, h - centre);
  if (half2 < 0) return {};
  const double half = std::sqrt(half2);
  return {h - half * along, h + half * along};
}

std::vector<Point2> crossings(const Carrier& p, const Carrier& q) {
  if (!p.circle && !q.circle) {
    const double det = cross(p.along, q.along);
    if (std::fabs(det) < kParallel) return {};
    return {p.at + (cross(q.at - p.at, q.along) / det) * p.along};
  }
  if (!p.circle) return line_circle(p.at, p.along, q.centre, q.radius);
  if (!q.circle) return line_circle(q.at, q.along, p.centre, p.radius);
  const Point2 axis = q.centre - p.centre;
  const double distance = norm(axis);
  if (!(distance > 0)) return {};
  const Point2 u = (1 / distance) * axis;
  const double from_p = (distance * distance + p.radius * p.radius - q.radius * q.radius) / (2 * distance);
  return line_circle(p.centre + from_p * u, left_of(u), p.centre, p.radius);
}

Sides inner_contour(const Sides& outer, double d) {
  const std::size_t n = outer.size();
  std::vector<Carrier> moved;
  for (const TunnelSide& s : outer) moved.push_back(carrier_of(s, s.on_axis ? 0 : d));
  std::vector<Point2> end(n);
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t next = (k + 1) % n;
    const Point2 corner = outer[k].b, t = tangent_at(outer[k], corner), u = tangent_at(outer[next], corner);
    if (std::fabs(cross(t, u)) < kParallel && dot(t, u) > 0 && outer[k].on_axis == outer[next].on_axis) {
      end[k] = corner + d * left_of(t);
      continue;
    }
    const auto points = crossings(moved[k], moved[next]);
    if (points.empty()) refuse("le revêtement de " + number(d) + " m est trop épais au sommet (" + number(corner.x) + " ; " + number(corner.y) + ")");
    end[k] = *std::min_element(points.begin(), points.end(), [&](Point2 a, Point2 b) { return norm(a - corner) < norm(b - corner); });
  }
  Sides inner = outer;
  for (std::size_t k = 0; k < n; ++k) {
    TunnelSide& s = inner[k];
    s.a = end[(k + n - 1) % n], s.b = end[k];
    bool kept = true;
    if (curved(s)) {
      const Point2 from = s.a - moved[k].centre, to = s.b - moved[k].centre;
      double angle = std::atan2(cross(from, to), dot(from, to)) / kDegree;
      if (angle * s.arc_angle < 0) angle += std::copysign(kFullTurn, s.arc_angle);
      kept = std::fabs(angle - s.arc_angle) < kFullTurn / 2;
      s.arc_angle = angle;
    } else {
      kept = dot(s.b - s.a, outer[k].b - outer[k].a) > 0;
    }
    if (!kept) refuse("un côté du contour disparaît sous le revêtement de " + number(d) + " m");
  }
  return inner;
}

struct Hit {
  std::size_t side;
  double on_side;
  double on_line;
  Point2 at;
};

std::vector<Hit> meet(const Sides& sides, Point2 a, Point2 b, double tolerance) {
  std::vector<Hit> hits;
  const Point2 v = b - a;
  const double length = norm(v);
  const Carrier line{false, a, (1 / length) * v, {}, 0};
  for (std::size_t k = 0; k < sides.size(); ++k) {
    const double side_length = length_of(sides[k]);
    for (const Point2& p : crossings(line, carrier_of(sides[k], 0))) {
      const double t = dot(p - a, line.along) / length;
      const double s = curved(sides[k]) ? arc_parameter(arc_of(sides[k]), p)
                                        : dot(p - sides[k].a, sides[k].b - sides[k].a) / (side_length * side_length);
      if (t < -tolerance / length || t > 1 + tolerance / length || s < -tolerance / side_length || s > 1 + tolerance / side_length) continue;
      Point2 at = p;
      for (const Point2& vertex : {sides[k].a, sides[k].b})
        if (norm(p - vertex) <= tolerance) at = vertex;
      hits.push_back({k, std::clamp(s, 0.0, 1.0), std::clamp(t, 0.0, 1.0), at});
    }
  }
  return hits;
}

Sides cut(const Sides& sides, std::vector<Hit> hits, double tolerance) {
  std::sort(hits.begin(), hits.end(), [](const Hit& p, const Hit& q) { return p.on_side < q.on_side; });
  Sides out;
  for (std::size_t k = 0; k < sides.size(); ++k) {
    TunnelSide rest = sides[k];
    double from = 0;
    for (const Hit& h : hits) {
      if (h.side != k || norm(h.at - rest.a) <= tolerance || norm(h.at - sides[k].b) <= tolerance) continue;
      out.push_back({rest.a, h.at, sides[k].arc_angle * (h.on_side - from), rest.on_axis});
      rest.a = h.at, from = h.on_side;
    }
    rest.arc_angle = sides[k].arc_angle * (1 - from);
    out.push_back(rest);
  }
  return out;
}

bool on_straight_side(const Sides& contour, Point2 p, double tolerance) {
  return std::any_of(contour.begin(), contour.end(), [&](const TunnelSide& s) {
    if (curved(s)) return false;
    const Point2 t = unit(s.b - s.a);
    const double at = dot(p - s.a, t);
    return std::fabs(cross(t, p - s.a)) <= tolerance && at >= 0 && at <= length_of(s);
  });
}

std::vector<TunnelDividerPart> divider_parts(const Sides& contour, const TunnelDivider& divider, int index, const std::vector<Hit>& hits,
                                             double tolerance) {
  std::vector<std::pair<double, Point2>> stops{{0, divider.a}, {1, divider.b}};
  for (const Hit& h : hits) stops.push_back({h.on_line, h.at});
  std::sort(stops.begin(), stops.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
  std::vector<TunnelDividerPart> parts;
  Point2 from = stops.front().second;
  for (const auto& [t, p] : stops) {
    if (norm(p - from) <= tolerance) {
      if (t < 1) from = p;
      continue;
    }
    const Point2 middle = 0.5 * (from + p);
    if (inside_contour(contour, middle) && !on_straight_side(contour, middle, tolerance)) parts.push_back({from, p, index});
    from = p;
  }
  return parts;
}

std::vector<TunnelDividerPart> split_at_junctions(const std::vector<TunnelDividerPart>& parts, double tolerance) {
  std::vector<TunnelDividerPart> out;
  for (const TunnelDividerPart& p : parts) {
    std::vector<Hit> junctions;
    for (const TunnelDividerPart& q : parts)
      if (q.divider != p.divider)
        for (const Hit& h : meet({{q.a, q.b}}, p.a, p.b, tolerance)) junctions.push_back({0, h.on_line, 0, h.at});
    for (const TunnelSide& s : cut({{p.a, p.b}}, junctions, tolerance)) out.push_back({s.a, s.b, p.divider});
  }
  return out;
}

std::vector<double> bolt_angles(const RadialBolts& row) {
  const double range = row.to - row.from;
  const bool full = std::fabs(std::fabs(range) - kFullTurn) < kFullTurn * kSamePoint;
  std::vector<double> angles;
  for (int k = 0; k < row.count; ++k)
    angles.push_back(row.count == 1 ? row.from + range / 2 : row.from + range * k / (full ? row.count : row.count - 1));
  return angles;
}

struct Head {
  Hit hit;
  Point2 normal;
};

std::optional<Head> head_at(const Sides& contour, double angle, double reach, double tolerance) {
  const std::vector<Hit> hits = meet(contour, {0, 0}, reach * direction(angle), tolerance);
  const Hit* farthest = nullptr;
  for (const Hit& h : hits)
    if (!contour[h.side].on_axis && (!farthest || h.on_line > farthest->on_line)) farthest = &h;
  if (!farthest) return std::nullopt;
  Point2 inwards{0, 0};
  for (const TunnelSide& s : contour)
    if (!s.on_axis && (norm(s.a - farthest->at) <= tolerance || norm(s.b - farthest->at) <= tolerance))
      inwards = inwards + left_of(tangent_at(s, farthest->at));
  if (norm(inwards) == 0) inwards = left_of(tangent_at(contour[farthest->side], farthest->at));
  return Head{*farthest, -1 * unit(inwards)};
}

void check_bolts(const RadialBolts& row, const std::string& who) {
  if (row.count < 1) refuse(who + ", nombre de boulons au moins égal à 1 attendu");
  if (!(row.length > 0) || !std::isfinite(row.length)) refuse(who + ", longueur strictement positive attendue");
  if (!(std::fabs(row.to - row.from) <= kFullTurn)) refuse(who + ", les angles couvrent au plus 360°");
  if (row.count > 1 && row.to == row.from) refuse(who + ", plusieurs boulons demandent deux angles différents");
}

void move(Sides& sides, Point2 by) {
  for (TunnelSide& s : sides) s.a = s.a + by, s.b = s.b + by;
}

Point2 off_the_chords(const Sides& contour, Point2 p) {
  constexpr double kHair = 1e-7;
  constexpr double kTurn = 50;
  const double hair = kHair * size_of(contour);
  const auto on_a_chord = [&](Point2 q) {
    return std::any_of(contour.begin(), contour.end(), [&](const TunnelSide& s) {
      return curved(s) && std::fabs(cross(unit(s.b - s.a), q - s.a)) < hair / 10;
    });
  };
  Point2 q = p;
  for (int k = 1; on_a_chord(q) && k <= kFullTurn / kTurn; ++k) q = p + hair * direction(kTurn * k);
  return q;
}

}

bool inside_contour(const std::vector<TunnelSide>& contour, const Point2& point) {
  const Point2 p = off_the_chords(contour, point);
  int winding = 0;
  for (const TunnelSide& s : contour) {
    const double left = cross(s.b - s.a, p - s.a);
    if (s.a.y <= p.y && s.b.y > p.y && left > 0) ++winding;
    if (s.a.y > p.y && s.b.y <= p.y && left < 0) --winding;
    if (!curved(s)) continue;
    const Arc arc = arc_of(s);
    if (norm(p - arc.centre) < arc.radius && left * arc.sweep < 0) winding += arc.sweep > 0 ? 1 : -1;
  }
  return winding != 0;
}

TunnelSegment tunnel_closing_arc(const TunnelSection& section) {
  const Chain chain = chain_of(section);
  const Point2 p = chain.end, t = chain.tangent;
  if (std::fabs(p.x) <= kSamePoint * size_of(chain.sides)) refuse("la chaîne finit déjà sur l'axe de symétrie");
  if (std::fabs(t.y) < kParallel) refuse("aucun arc tangent ne rejoint l'axe : la chaîne finit perpendiculaire à lui");
  const double r = p.x / t.y;
  TunnelSegment arc;
  arc.radius = std::fabs(r);
  const double heading = std::atan2(t.y, t.x);
  const double half_turns = heading / kPi;
  arc.angle = (r > 0 ? std::floor(half_turns) + 1 - half_turns : std::ceil(half_turns) - 1 - half_turns) * kPi / kDegree;
  return arc;
}

TunnelLayout tunnel_layout(const TunnelSection& section) {
  Sides contour = closed_contour(section);
  const double size = size_of(contour), tolerance = kSamePoint * size;
  const double d = section.lining_thickness;
  if (!(d >= 0) || !std::isfinite(d)) refuse("épaisseur de revêtement positive ou nulle attendue");
  TunnelLayout out;
  if (d > 0) out.intrados = inner_contour(contour, d);
  out.area = signed_area(contour);
  out.inner_area = d > 0 ? signed_area(out.intrados) : out.area;
  for (const TunnelSide& s : contour)
    if (!s.on_axis) out.lining_length += length_of(s);

  std::tie(out.y_min, out.y_max) = extent(contour, {0, 1});
  out.y_min += section.origin.y, out.y_max += section.origin.y;

  std::vector<Hit> outer_cuts, inner_cuts;
  for (std::size_t k = 0; k < section.dividers.size(); ++k) {
    const TunnelDivider& divider = section.dividers[k];
    const std::string who = "ligne de division " + std::to_string(k + 1);
    if (!(norm(divider.b - divider.a) > tolerance)) refuse(who + ", longueur nulle");
    const std::vector<Hit> hits = meet(contour, divider.a, divider.b, tolerance);
    const auto parts = divider_parts(contour, divider, int(k), hits, tolerance);
    if (parts.empty()) refuse(who + ", elle ne passe pas dans la section");
    out.dividers.insert(out.dividers.end(), parts.begin(), parts.end());
    outer_cuts.insert(outer_cuts.end(), hits.begin(), hits.end());
    if (d > 0)
      for (const Hit& h : meet(out.intrados, divider.a, divider.b, tolerance)) inner_cuts.push_back(h);
  }
  out.dividers = split_at_junctions(out.dividers, tolerance);
  if (!section.bolts.empty() && !inside_contour(contour, {0, 0}) && !on_straight_side(contour, {0, 0}, tolerance))
    refuse("les boulons rayonnent de l'origine du repère de la section, qui doit être dans le contour");
  for (std::size_t r = 0; r < section.bolts.size(); ++r) {
    const RadialBolts& row = section.bolts[r];
    const std::string who = "rangée de boulons " + std::to_string(r + 1);
    check_bolts(row, who);
    for (const double angle : bolt_angles(row)) {
      const auto head = head_at(contour, angle, 2 * size, tolerance);
      if (!head) refuse(who + ", la direction " + number(angle) + "° ne rencontre pas le revêtement");
      outer_cuts.push_back(head->hit);
      out.bolts.push_back({head->hit.at, head->hit.at + row.length * head->normal, int(r)});
    }
  }
  out.contour = cut(contour, outer_cuts, tolerance);
  out.intrados = cut(out.intrados, inner_cuts, tolerance);

  move(out.contour, section.origin), move(out.intrados, section.origin);
  for (auto& p : out.dividers) p.a = p.a + section.origin, p.b = p.b + section.origin;
  for (auto& b : out.bolts) b.head = b.head + section.origin, b.foot = b.foot + section.origin;
  return out;
}

}
