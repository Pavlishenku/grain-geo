#include "grain/geo/dxf_geometry.h"

#include <cmath>
#include <numbers>

#include "grain/core.h"
#include "grain/dxf_entities.h"

namespace grain::geo {

namespace {

constexpr double kDegree = std::numbers::pi / 180.0;

bool refused_entity(const std::string& name) { return name == "SPLINE" || name == "ELLIPSE" || name == "INSERT"; }

const char* entity_name(DxfKind k) {
  switch (k) {
    case DxfKind::Polyline: return "polyligne";
    case DxfKind::Line: return "LINE";
    case DxfKind::Arc: return "ARC";
    case DxfKind::Circle: return "CIRCLE";
    case DxfKind::Point: return "POINT";
  }
  return "entité";
}

class Importer {
 public:
  explicit Importer(double scale) : scale_(scale) {
    require(std::isfinite(scale) && scale > 0, "DXF : l'échelle doit être finie et > 0");
  }

  DxfGeometry run(const DxfEntities& drawing) {
    for (const std::string& name : drawing.skipped)
      require(!refused_entity(name), "DXF : entité " + name + " non représentable (courbe ou bloc), refusée");
    out_.skipped = drawing.skipped;
    for (std::size_t i = 0; i < drawing.entities.size(); ++i) {
      where_ = "DXF : entité " + std::to_string(i + 1) + " (" + entity_name(drawing.entities[i].kind) + ", calque '" +
               drawing.entities[i].layer + "')";
      add(drawing.entities[i]);
    }
    const Geometry& g = out_.geometry;
    require(!(g.polygons.empty() && g.lines.empty() && g.points.empty()),
            "DXF : aucun polygone, aucune ligne ni aucun point dans la section ENTITIES");
    return std::move(out_);
  }

 private:
  Point2 point(const DxfPoint& p) const { return {scale_ * p.x, scale_ * p.y}; }

  void add(const DxfEntity& e) {
    switch (e.kind) {
      case DxfKind::Polyline: add_polyline(e); break;
      case DxfKind::Line: add_line(point(e.points[0]), point(e.points[1]), 0.0, e.layer); break;
      case DxfKind::Arc: add_arc(e); break;
      case DxfKind::Circle: add_circle(e); break;
      case DxfKind::Point:
        out_.geometry.points.push_back({point(e.points[0])});
        out_.point_layers.push_back(e.layer);
        break;
    }
  }

  static double bulge_angle(double b) { return 4.0 * std::atan(b) / kDegree; }

  void add_polyline(const DxfEntity& e) {
    std::vector<Point2> v;
    for (const DxfPoint& p : e.points) v.push_back(point(p));
    std::vector<double> bulges = e.bulges;
    bool closed = (e.flags & 1) != 0;
    if (v.size() >= 3 && v.front().x == v.back().x && v.front().y == v.back().y) {
      require(bulges.back() == 0.0, where_ + " : renflement sur le sommet de fermeture répété");
      v.pop_back();
      bulges.pop_back();
      closed = true;
    }
    require(v.size() >= 2, where_ + " : moins de 2 sommets");
    const std::size_t sides = closed ? v.size() : v.size() - 1;
    for (std::size_t k = 0; k < sides; ++k) {
      const Point2& a = v[k];
      const Point2& b = v[(k + 1) % v.size()];
      require(a.x != b.x || a.y != b.y, where_ + " : côté " + std::to_string(k + 1) + " de longueur nulle");
    }
    if (!closed) {
      require(bulges.back() == 0.0, where_ + " : renflement sur le dernier sommet d'une polyligne ouverte");
      for (std::size_t k = 0; k < sides; ++k) add_line(v[k], v[k + 1], bulge_angle(bulges[k]), e.layer);
      return;
    }
    SoilPolygon polygon;
    polygon.vertices = v;
    bool curved = false;
    for (double b : bulges) curved = curved || b != 0.0;
    if (curved)
      for (double b : bulges) polygon.arc_angles.push_back(bulge_angle(b));
    require(v.size() >= (curved ? 2u : 3u), where_ + " : polyligne fermée de moins de 3 sommets (2 avec un arc)");
    out_.geometry.polygons.push_back(std::move(polygon));
    out_.polygon_layers.push_back(e.layer);
  }

  void add_line(const Point2& a, const Point2& b, double arc_angle, const std::string& layer) {
    GeometryLine line{a, b};
    line.arc_angle = arc_angle;
    out_.geometry.lines.push_back(line);
    out_.line_layers.push_back(layer);
  }

  void add_arc(const DxfEntity& e) {
    require(e.radius > 0, where_ + " : rayon non positif");
    double sweep = std::fmod(e.end_angle - e.start_angle, 360.0);
    if (sweep < 0) sweep += 360.0;
    require(sweep > 0, where_ + " : arc d'un tour complet (dessiner un CIRCLE)");
    const Point2 c = point(e.points[0]);
    const double r = scale_ * e.radius;
    const Point2 a{c.x + r * std::cos(e.start_angle * kDegree), c.y + r * std::sin(e.start_angle * kDegree)};
    const Point2 b{c.x + r * std::cos(e.end_angle * kDegree), c.y + r * std::sin(e.end_angle * kDegree)};
    add_line(a, b, sweep, e.layer);
  }

  void add_circle(const DxfEntity& e) {
    require(e.radius > 0, where_ + " : rayon non positif");
    const Point2 c = point(e.points[0]);
    const double r = scale_ * e.radius;
    SoilPolygon disk;
    disk.vertices = {{c.x - r, c.y}, {c.x + r, c.y}};
    disk.arc_angles = {180.0, 180.0};
    out_.geometry.polygons.push_back(std::move(disk));
    out_.polygon_layers.push_back(e.layer);
  }

  double scale_;
  DxfGeometry out_;
  std::string where_;
};

}

DxfGeometry geometry_from_dxf(const std::string& text, double scale) {
  Importer importer(scale);
  return importer.run(read_dxf_entities(text));
}

}
