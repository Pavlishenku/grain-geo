#include "grain/lem/sliced_mass.h"

#include <algorithm>
#include <cmath>
#include <functional>

#include "grain/core.h"
#include "grain/lem/loads.h"
#include "grain/lem/strength.h"

namespace grain::lem {

namespace {

constexpr double kMergeWidth = 1e-6;
constexpr double kEndTolerances = 1e3;
constexpr int kCrackBisections = 60;

void check(bool ok, const std::string& msg) { require(ok, "équilibre limite : " + msg); }

class SlipLine {
 public:
  explicit SlipLine(const SlipSurface& s) : surface_(s) {
    if (s.kind == SlipSurface::Kind::Circle) {
      check(std::isfinite(s.radius) && s.radius > 0 && std::isfinite(s.centre.x) && std::isfinite(s.centre.y),
            "cercle de glissement : rayon positif et centre fini attendus");
      x_begin_ = s.centre.x - s.radius;
      x_end_ = s.centre.x + s.radius;
      return;
    }
    check(s.points.size() >= 2, "surface de glissement polyligne : au moins deux points");
    for (std::size_t i = 0; i < s.points.size(); ++i) {
      check(std::isfinite(s.points[i].x) && std::isfinite(s.points[i].y), "surface de glissement : point non fini");
      check(i == 0 || s.points[i].x > s.points[i - 1].x,
            "surface de glissement polyligne : abscisses strictement croissantes attendues");
    }
    x_begin_ = s.points.front().x;
    x_end_ = s.points.back().x;
  }

  double x_begin() const { return x_begin_; }
  double x_end() const { return x_end_; }

  double at(double x) const {
    if (surface_.kind == SlipSurface::Kind::Circle) {
      const double d = x - surface_.centre.x;
      return surface_.centre.y - std::sqrt(std::max(0.0, surface_.radius * surface_.radius - d * d));
    }
    const std::vector<Point2>& p = surface_.points;
    std::size_t i = 1;
    while (i + 1 < p.size() && x > p[i].x) ++i;
    return line_through(p[i - 1], p[i]).at(x);
  }

  std::vector<double> crossings(const Line& line, double x0, double x1) const {
    std::vector<double> out;
    const auto add = [&](double x) {
      if (x > x0 && x < x1) out.push_back(x);
    };
    if (surface_.kind == SlipSurface::Kind::Circle) {
      const Point2& c = surface_.centre;
      const double m = line.slope, k = line.at(c.x) - c.y;
      const double qa = 1 + m * m, qb = m * k, qc = k * k - surface_.radius * surface_.radius;
      const double disc = qb * qb - qa * qc;
      if (disc < 0) return out;
      for (const double sign : {-1.0, 1.0}) {
        const double d = (-qb + sign * std::sqrt(disc)) / qa;
        if (m * d + k <= 0) add(c.x + d);
      }
      return out;
    }
    const std::vector<Point2>& p = surface_.points;
    for (std::size_t i = 0; i + 1 < p.size(); ++i) {
      const double d0 = p[i].y - line.at(p[i].x), d1 = p[i + 1].y - line.at(p[i + 1].x);
      if (d0 * d1 < 0) add(p[i].x + (p[i + 1].x - p[i].x) * d0 / (d0 - d1));
    }
    return out;
  }

  std::vector<double> vertices() const {
    std::vector<double> x;
    for (const Point2& p : surface_.points) x.push_back(p.x);
    return x;
  }

 private:
  const SlipSurface& surface_;
  double x_begin_ = 0, x_end_ = 0;
};

struct Span {
  double x0, x1;
};

class Slicer {
 public:
  Slicer(const PreparedSlope& slope, const SlipSurface& surface, const Cut& cut)
      : slope_(slope), columns_(slope.columns), line_(surface), cut_(cut) {}

  SlicedMass build() const {
    SlicedMass best;
    std::string refusal = "la surface de glissement ne coupe pas le terrain";
    for (const Span& span : spans()) {
      const std::string why = end_refusal(span.x0, true) + end_refusal(span.x1, false);
      if (!why.empty()) {
        refusal = why;
        continue;
      }
      SlicedMass mass = cut(cut_.cracked && slope_.model.tension_crack ? truncated(span) : span);
      if (best.slices.empty() || mass.weight() > best.weight()) best = std::move(mass);
    }
    check(!best.slices.empty(), refusal);
    return best;
  }

 private:
  double base_at(std::size_t slab, double x) const {
    return std::max(line_.at(x), columns_.bedrock(slab, x, slope_.model.materials));
  }

  std::vector<double> slab_cuts(std::size_t k, double lo, double hi) const {
    const Slab& slab = columns_.slabs()[k];
    std::vector<double> x{lo, hi};
    const auto add = [&](const Line& l) {
      const std::vector<double> c = line_.crossings(l, lo, hi);
      x.insert(x.end(), c.begin(), c.end());
    };
    for (const Layer& l : slab.layers) add(l.bottom), add(l.top);
    for (const double v : line_.vertices())
      if (v > lo && v < hi) x.push_back(v);
    std::sort(x.begin(), x.end());
    return x;
  }

  std::vector<Span> spans() const {
    std::vector<Span> out;
    const double begin = std::max(line_.x_begin(), columns_.x_min()), end = std::min(line_.x_end(), columns_.x_max());
    if (end <= begin) return out;
    const std::vector<Slab>& slabs = columns_.slabs();
    for (std::size_t k = columns_.slab_at(begin); k < slabs.size() && slabs[k].x0 < end; ++k) {
      const std::vector<double> x = slab_cuts(k, std::max(begin, slabs[k].x0), std::min(end, slabs[k].x1));
      for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        const double mid = (x[i] + x[i + 1]) / 2;
        if (slabs[k].ground().at(mid) - base_at(k, mid) <= columns_.tolerance()) continue;
        if (!out.empty() && out.back().x1 == x[i]) out.back().x1 = x[i + 1];
        else out.push_back({x[i], x[i + 1]});
      }
    }
    return out;
  }

  std::string end_refusal(double x, bool is_left) const {
    const std::size_t inner = columns_.slab_at(x, !is_left);
    const double base = base_at(inner, x);
    const double close = kEndTolerances * columns_.tolerance();
    if (columns_.slabs()[inner].ground().at(x) - base <= close) return "";
    if (x <= columns_.x_min() || x >= columns_.x_max())
      return "la surface de glissement sort du modèle par un côté ";
    const std::size_t outer = columns_.slab_at(x, is_left);
    if (outer != inner && columns_.slabs()[outer].ground().at(x) <= base + close) return "";
    return "la surface de glissement s'arrête sous le terrain ";
  }

  Span truncated(const Span& span) const {
    const double depth = slope_.model.tension_crack->depth;
    const bool right = *cut_.cracked == Direction::Right;
    const auto excess = [&](double x, bool beyond) {
      const std::size_t k = columns_.slab_at(x, right != beyond);
      return columns_.slabs()[k].ground().at(x) - base_at(k, x) - depth;
    };
    std::vector<double> x = forced_cuts(span);
    if (!right) std::reverse(x.begin(), x.end());
    check(excess(x.front(), true) < 0, "fissure de traction : l'extrémité amont est une face plus haute que la fissure");
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
      double near = x[i], far = x[i + 1];
      if (excess(far, false) >= 0) {
        for (int k = 0; k < kCrackBisections; ++k) {
          const double mid = (near + far) / 2;
          (excess(mid, false) < 0 ? near : far) = mid;
        }
        return right ? Span{far, span.x1} : Span{span.x0, far};
      }
      if (i + 2 < x.size() && excess(far, true) >= 0) return right ? Span{far, span.x1} : Span{span.x0, far};
    }
    fail("équilibre limite : fissure de traction : la masse est partout moins épaisse que la fissure");
  }

  std::vector<double> forced_cuts(const Span& span) const {
    std::vector<double> forced;
    const std::vector<Slab>& slabs = columns_.slabs();
    for (std::size_t k = columns_.slab_at(span.x0); k < slabs.size() && slabs[k].x0 < span.x1; ++k) {
      const std::vector<double> x = slab_cuts(k, std::max(span.x0, slabs[k].x0), std::min(span.x1, slabs[k].x1));
      forced.insert(forced.end(), x.begin(), x.end());
    }
    return forced;
  }

  std::vector<double> boundaries(const Span& span) const {
    std::vector<double> forced = forced_cuts(span);
    for (const double x : cut_.abscissae)
      if (x > span.x0 && x < span.x1) forced.push_back(x);
    std::sort(forced.begin(), forced.end());
    const double width = span.x1 - span.x0;
    std::vector<double> out{span.x0};
    for (const double x : forced) {
      if (x - out.back() <= kMergeWidth * width || span.x1 - x <= kMergeWidth * width) continue;
      out.push_back(x);
    }
    out.push_back(span.x1);
    std::vector<double> cut{span.x0};
    for (std::size_t i = 0; i + 1 < out.size(); ++i) {
      const int n = std::max(1, static_cast<int>(std::ceil((out[i + 1] - out[i]) / (width / cut_.slices) - 1e-9)));
      for (int j = 1; j <= n; ++j) cut.push_back(out[i] + (out[i + 1] - out[i]) * j / n);
    }
    return cut;
  }

  SlicedMass cut(const Span& span) const {
    SlicedMass mass;
    const std::vector<double> x = boundaries(span);
    for (std::size_t i = 0; i + 1 < x.size(); ++i) mass.slices.push_back(slice(x[i], x[i + 1]));
    return mass;
  }

  Slice slice(double x0, double x1) const {
    const double mid = (x0 + x1) / 2;
    const std::size_t k = columns_.slab_at(mid);
    const Line& ground = columns_.slabs()[k].ground();
    Slice s;
    s.base_left = {x0, std::min(base_at(k, x0), ground.at(x0))};
    s.base_right = {x1, std::min(base_at(k, x1), ground.at(x1))};
    s.top_left = ground.at(x0);
    s.top_right = ground.at(x1);
    s.material = columns_.material_at(k, mid, base_at(k, mid));
    check(s.material >= 0, "la surface de glissement sort du massif de sol par sa base");
    const Point2 above{-(s.base_right.y - s.base_left.y), x1 - x0};
    s.soil = columns_.weigh(x0, x1, {HalfPlane{s.base_left, above}}, slope_.model.materials);
    const SlopeMaterial& m = slope_.model.materials[static_cast<std::size_t>(s.material)];
    s.u = pore_pressure(slope_, m, s.middle());
    add_ground_loads(slope_, x0, x1, s);
    return s;
  }

  const PreparedSlope& slope_;
  const SoilColumns& columns_;
  SlipLine line_;
  const Cut& cut_;
};

void check_material(const SlopeMaterial& m) {
  const std::string who = "matériau « " + m.name + " » : ";
  check(std::isfinite(m.gamma_unsat) && m.gamma_unsat >= 0 && std::isfinite(m.gamma_sat) && m.gamma_sat >= 0,
        who + "poids volumiques positifs attendus");
  check(m.r_u >= 0 && m.r_u < 1, who + "r_u dans [0, 1[ attendu");
  validate_strength(m);
}

SlopeModel checked(const SlopeModel& m) {
  check(m.polygon_material.size() == m.geometry.polygons.size(), "un matériau par polygone de sol attendu");
  for (const int i : m.polygon_material)
    check(i >= 0 && i < static_cast<int>(m.materials.size()), "matériau de polygone inconnu");
  for (const SlopeMaterial& mat : m.materials) check_material(mat);
  check(std::isfinite(m.gamma_w) && m.gamma_w > 0, "poids volumique de l'eau positif attendu");
  for (std::size_t i = 0; i < m.phreatic.points.size(); ++i) {
    const Point2& p = m.phreatic.points[i];
    check(std::isfinite(p.x) && std::isfinite(p.y), "nappe : point non fini");
    check(i == 0 || p.x > m.phreatic.points[i - 1].x, "nappe : abscisses strictement croissantes attendues");
  }
  if (m.pore_field)
    check(!m.pore_field->mesh.elements.empty() && m.pore_field->p_w.size() == m.pore_field->mesh.nodes.size(),
          "champ de pressions : un maillage et une valeur par nœud attendus");
  return m;
}

}

double SlicedMass::weight() const {
  double w = 0;
  for (const Slice& s : slices) w += s.soil.weight;
  return w;
}

PreparedSlope::PreparedSlope(const SlopeModel& m) : model(checked(m)), columns(model) {
  validate_loads(model, columns);
  if (model.pore_field) pore_field.emplace(model.pore_field->mesh);
}

SlicedMass slice_mass(const PreparedSlope& slope, const SlipSurface& surface, const Cut& cut) {
  SlicedMass mass = Slicer(slope, surface, cut).build();
  add_concentrated_loads(slope, mass);
  if (cut.cracked) add_crack_water(slope, *cut.cracked, mass);
  return mass;
}

double pore_pressure(const PreparedSlope& slope, const SlopeMaterial& material, const Point2& p) {
  switch (material.pore_water) {
    case SlopeMaterial::PoreWater::None: return 0;
    case SlopeMaterial::PoreWater::Ratio:
      return material.r_u * slope.columns.overburden(p.x, p.y, slope.model.materials);
    case SlopeMaterial::PoreWater::Model: break;
  }
  if (slope.pore_field) return slope.pore_field->interpolate(slope.model.pore_field->p_w, p);
  const double level = slope.columns.water_level(p.x);
  return std::isfinite(level) ? slope.model.gamma_w * (level - p.y) : 0;
}

}
