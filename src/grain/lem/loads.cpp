#include "grain/lem/loads.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::lem {

namespace {

constexpr double kOnGround = 1e3;

void check(bool ok, const std::string& msg) { require(ok, "équilibre limite : " + msg); }

void append(const std::vector<Load>& from, std::vector<Load>& to) { to.insert(to.end(), from.begin(), from.end()); }

class FreeWater {
 public:
  explicit FreeWater(const PreparedSlope& slope) : columns_(slope.columns), gamma_w_(slope.model.gamma_w) {}

  void on_ground(const Point2& a, const Point2& b, std::vector<Load>& loads) const {
    const double pa = pressure(a), pb = pressure(b);
    if (pa <= 0 && pb <= 0) return;
    const double length = std::hypot(b.x - a.x, b.y - a.y);
    const Point2 n{(b.y - a.y) / length, -(b.x - a.x) / length};
    append(linear_traction(a, b, {pa * n.x, pa * n.y}, {pb * n.x, pb * n.y}), loads);
  }

  void on_face(double x, double foot, double top, double push, std::vector<Load>& loads) const {
    const double wet = std::min(top, columns_.water_level(x));
    if (wet - foot <= columns_.tolerance()) return;
    append(linear_traction({x, foot}, {x, wet}, {push * pressure({x, foot}), 0}, {push * pressure({x, wet}), 0}), loads);
  }

 private:
  double pressure(const Point2& p) const { return gamma_w_ * std::max(0.0, columns_.water_level(p.x) - p.y); }

  const SoilColumns& columns_;
  double gamma_w_;
};

class Surcharge {
 public:
  explicit Surcharge(const geo::LineLoad& load) : load_(load) {}
  bool vertical() const { return load_.a.x == load_.b.x; }
  double x() const { return load_.a.x; }

  void between(double lo, double hi, std::vector<Load>& loads) const {
    const double from = vertical() ? load_.a.y : load_.a.x, to = vertical() ? load_.b.y : load_.b.x;
    double t0 = (lo - from) / (to - from), t1 = (hi - from) / (to - from);
    if (t0 > t1) std::swap(t0, t1);
    t0 = std::max(t0, 0.0);
    t1 = std::min(t1, 1.0);
    if (t1 > t0) append(linear_traction(at(t0), at(t1), traction(t0), traction(t1)), loads);
  }

 private:
  Point2 at(double t) const {
    return {load_.a.x + t * (load_.b.x - load_.a.x), load_.a.y + t * (load_.b.y - load_.a.y)};
  }
  Point2 traction(double t) const {
    const double rise = load_.y_ref - at(t).y;
    const double p = load_.qx + t * (load_.qx_b.value_or(load_.qx) - load_.qx) + load_.qx_inc * rise;
    const double q = load_.qy + t * (load_.qy_b.value_or(load_.qy) - load_.qy) + load_.qy_inc * rise;
    if (load_.frame == geo::LineLoad::Frame::Global) return {p, q};
    const double length = std::hypot(load_.b.x - load_.a.x, load_.b.y - load_.a.y);
    const Point2 e{(load_.b.x - load_.a.x) / length, (load_.b.y - load_.a.y) / length};
    return {p * e.x - q * e.y, p * e.y + q * e.x};
  }

  const geo::LineLoad& load_;
};

bool on_ground(const SoilColumns& columns, const Point2& p) {
  const double close = kOnGround * columns.tolerance();
  if (p.x < columns.x_min() - close || p.x > columns.x_max() + close) return false;
  const double left = columns.slabs()[columns.slab_at(p.x, true)].ground().at(p.x);
  const double right = columns.slabs()[columns.slab_at(p.x)].ground().at(p.x);
  return p.y >= std::min(left, right) - close && p.y <= std::max(left, right) + close;
}

void validate_line_load(const geo::LineLoad& l, const SoilColumns& columns) {
  check(l.arc_angle == 0, "surcharge : un segment droit est attendu, pas un arc");
  for (const double v : {l.qx, l.qy, l.qx_b.value_or(0), l.qy_b.value_or(0), l.qx_inc, l.qy_inc, l.y_ref})
    check(std::isfinite(v), "surcharge : valeur non finie");
  check(l.a.x != l.b.x || l.a.y != l.b.y, "surcharge : segment de longueur nulle");
  std::vector<double> t{0, 1};
  for (const Slab& s : columns.slabs()) {
    const double k = l.a.x == l.b.x ? 0 : (s.x0 - l.a.x) / (l.b.x - l.a.x);
    if (k > 0 && k < 1) t.push_back(k);
  }
  for (const double k : t)
    check(on_ground(columns, {l.a.x + k * (l.b.x - l.a.x), l.a.y + k * (l.b.y - l.a.y)}),
          "surcharge : le segment doit suivre le terrain");
}

void validate_reinforcement(const Reinforcement& r) {
  const std::string who = "renforcement « " + r.name + " » : ";
  check(std::isfinite(r.head.x + r.head.y + r.tip.x + r.tip.y) && (r.head.x != r.tip.x || r.head.y != r.tip.y),
        who + "deux extrémités distinctes attendues");
  for (const double v : {r.tensile_strength, r.bond_strength, r.bonded_length, r.head_strength})
    check(std::isfinite(v) && v >= 0, who + "résistances et longueur scellée positives attendues");
  check(r.bonded_length <= std::hypot(r.tip.x - r.head.x, r.tip.y - r.head.y),
        who + "longueur scellée au plus égale à la longueur de la barre attendue");
  check(std::isfinite(r.spacing) && r.spacing > 0, who + "espacement positif attendu");
}

std::optional<double> crossing(const Reinforcement& r, const Slice& s) {
  const Point2 b{r.tip.x - r.head.x, r.tip.y - r.head.y};
  const Point2 c{s.base_right.x - s.base_left.x, s.base_right.y - s.base_left.y};
  const Point2 d{s.base_left.x - r.head.x, s.base_left.y - r.head.y};
  const double det = b.x * c.y - b.y * c.x;
  if (det <= 0) return std::nullopt;
  const double t = (d.x * c.y - d.y * c.x) / det, along = (d.x * b.y - d.y * b.x) / det;
  if (t < 0 || t > 1 || along < 0 || along >= 1) return std::nullopt;
  return t;
}

ReinforcementForce capacity(const Reinforcement& r, double t) {
  const double length = std::hypot(r.tip.x - r.head.x, r.tip.y - r.head.y);
  const double bonded = r.bonded_length > 0 ? r.bonded_length : length;
  const double behind = std::min(bonded, (1 - t) * length), front = bonded - behind;
  using Limit = ReinforcementForce::Limit;
  ReinforcementForce f;
  double T = r.tensile_strength;
  const auto limit = [&](double value, Limit why) {
    if (value < T) T = value, f.limit = why;
  };
  limit(r.bond_strength * behind, Limit::PullOut);
  limit(r.head_strength + r.bond_strength * front, Limit::Head);
  f.available = T / r.spacing;
  f.at = {r.head.x + t * (r.tip.x - r.head.x), r.head.y + t * (r.tip.y - r.head.y)};
  return f;
}

}

std::vector<Load> linear_traction(const Point2& a, const Point2& b, const Point2& ta, const Point2& tb) {
  const double length = std::hypot(b.x - a.x, b.y - a.y);
  std::vector<Load> out;
  const auto add = [&](double p, double q, bool along_x) {
    for (const auto& [force, at] : {std::pair{length * (2 * p + q) / 6, a}, std::pair{length * (p + 2 * q) / 6, b}})
      if (force != 0) out.push_back(along_x ? Load{force, 0, at} : Load{0, force, at});
  };
  add(ta.x, tb.x, true);
  add(ta.y, tb.y, false);
  return out;
}

void validate_loads(const SlopeModel& m, const SoilColumns& columns) {
  for (const geo::LineLoad& l : m.line_loads) validate_line_load(l, columns);
  for (const ConcentratedLoad& l : m.concentrated_loads) {
    check(std::isfinite(l.fx) && std::isfinite(l.fy), "charge concentrée : valeur non finie");
    check(on_ground(columns, l.at), "charge concentrée : le point doit être sur le terrain");
  }
  for (const Reinforcement& r : m.reinforcements) validate_reinforcement(r);
  if (m.tension_crack) {
    const TensionCrack& c = *m.tension_crack;
    check(std::isfinite(c.depth) && c.depth > 0, "fissure de traction : profondeur positive attendue");
    check(c.water_height >= 0 && c.water_height <= c.depth,
          "fissure de traction : hauteur d'eau entre 0 et la profondeur attendue");
  }
}

void add_ground_loads(const PreparedSlope& slope, double x0, double x1, Slice& slice) {
  const SoilColumns& columns = slope.columns;
  const std::vector<Slab>& slabs = columns.slabs();
  const FreeWater water(slope);
  const std::size_t first = columns.slab_at(x0), last = columns.slab_at(x1, true);
  std::vector<Surcharge> surcharges(slope.model.line_loads.begin(), slope.model.line_loads.end());
  const auto face = [&](std::size_t inner, std::size_t outer, double x, double base, double push) {
    if (inner == outer) return;
    const double foot = std::max(base, slabs[outer].ground().at(x)), top = slabs[inner].ground().at(x);
    if (top <= foot) return;
    water.on_face(x, foot, top, push, slice.loads);
    for (const Surcharge& s : surcharges)
      if (s.vertical() && std::fabs(s.x() - x) <= kOnGround * columns.tolerance()) s.between(foot, top, slice.loads);
  };
  face(first, columns.slab_at(x0, true), x0, slice.base_left.y, 1);
  for (std::size_t k = first; k <= last; ++k) {
    const Line& ground = slabs[k].ground();
    const double a = std::max(x0, slabs[k].x0), b = std::min(x1, slabs[k].x1);
    if (b > a) water.on_ground({a, ground.at(a)}, {b, ground.at(b)}, slice.loads);
    if (k == last) break;
    constexpr double kNoBase = -std::numeric_limits<double>::infinity();
    face(k, k + 1, slabs[k].x1, kNoBase, -1);
    face(k + 1, k, slabs[k].x1, kNoBase, 1);
  }
  face(last, columns.slab_at(x1), x1, slice.base_right.y, -1);
  for (const Surcharge& s : surcharges)
    if (!s.vertical()) s.between(x0, x1, slice.loads);
}

void add_concentrated_loads(const PreparedSlope& slope, SlicedMass& mass) {
  for (const ConcentratedLoad& l : slope.model.concentrated_loads)
    for (std::size_t i = 0; i < mass.slices.size(); ++i) {
      Slice& s = mass.slices[i];
      const bool last = i + 1 == mass.slices.size();
      if (l.at.x < s.base_left.x || l.at.x > s.base_right.x || (l.at.x == s.base_right.x && !last)) continue;
      const double w = (l.at.x - s.base_left.x) / (s.base_right.x - s.base_left.x);
      const double base = s.base_left.y + w * (s.base_right.y - s.base_left.y);
      if (l.at.y >= base) s.loads.push_back({l.fx, l.fy, l.at});
    }
}

void add_crack_water(const PreparedSlope& slope, Direction direction, SlicedMass& mass) {
  const double h = slope.model.tension_crack ? slope.model.tension_crack->water_height : 0;
  if (h <= 0) return;
  const bool right = direction == Direction::Right;
  Slice& s = right ? mass.slices.front() : mass.slices.back();
  const Point2 bottom = right ? s.base_left : s.base_right;
  s.loads.push_back({(right ? 1 : -1) * slope.model.gamma_w * h * h / 2, 0, {bottom.x, bottom.y + h / 3}});
}

std::vector<ReinforcementForce> add_reinforcements(const PreparedSlope& slope, Direction direction, SlicedMass& mass) {
  std::vector<ReinforcementForce> out;
  const double sign = direction == Direction::Right ? 1 : -1;
  for (std::size_t k = 0; k < slope.model.reinforcements.size(); ++k) {
    const Reinforcement& r = slope.model.reinforcements[k];
    Slice* crossed = nullptr;
    double t = 2;
    for (Slice& s : mass.slices)
      if (const std::optional<double> c = crossing(r, s); c && *c < t) t = *c, crossed = &s;
    if (!crossed) continue;
    ReinforcementForce f = capacity(r, t);
    f.reinforcement = static_cast<int>(k);
    Point2 e{r.tip.x - r.head.x, r.tip.y - r.head.y};
    if (r.orientation == Reinforcement::Orientation::Tangent)
      e = {sign * (crossed->base_left.x - crossed->base_right.x), sign * (crossed->base_left.y - crossed->base_right.y)};
    const double length = std::hypot(e.x, e.y);
    (r.action == Reinforcement::Action::Active ? crossed->loads : crossed->mobilised)
        .push_back({f.available * e.x / length, f.available * e.y / length, f.at});
    out.push_back(f);
  }
  return out;
}

}
