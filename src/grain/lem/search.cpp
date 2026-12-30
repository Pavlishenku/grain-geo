#include "grain/lem/search.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "grain/core.h"
#include "grain/errors.h"
#include "grain/lem/analysis.h"
#include "grain/random.h"
#include "grain/parallel.h"

namespace grain::lem {

namespace {

constexpr std::size_t kBatch = 64;
constexpr double kFirstStep = 0.5, kStepGrowth = 1.3, kStepReduction = 0.7, kSmallestStep = 1e-6;
constexpr int kStalled = 15;
constexpr double kInertia = 0.7298, kAttraction = 1.49618, kLargestVelocity = 0.5;
constexpr double kNegativeStrength = 0.01;
constexpr double kInfinity = std::numeric_limits<double>::infinity();

void check(bool ok, const std::string& msg) { require(ok, "recherche de la surface critique : " + msg); }

bool inside(const std::vector<Point2>& polygon, const Point2& p) {
  bool in = false;
  for (std::size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
    const Point2 &a = polygon[i], &b = polygon[j];
    if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
  }
  return in;
}

double cross(const Point2& o, const Point2& a, const Point2& b) {
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

bool segments_cross(const Point2& a, const Point2& b, const Point2& c, const Point2& d) {
  return cross(a, b, c) * cross(a, b, d) < 0 && cross(c, d, a) * cross(c, d, b) < 0;
}

bool enters(const std::vector<Point2>& surface, const std::vector<Point2>& zone) {
  for (const Point2& p : surface)
    if (inside(zone, p)) return true;
  for (std::size_t i = 0; i + 1 < surface.size(); ++i)
    for (std::size_t k = 0; k < zone.size(); ++k)
      if (segments_cross(surface[i], surface[i + 1], zone[k], zone[(k + 1) % zone.size()])) return true;
  return false;
}

double largest_height(const SlicedMass& mass) {
  double h = 0;
  for (const Slice& s : mass.slices)
    h = std::max({h, s.top_left - s.base_left.y, s.top_right - s.base_right.y});
  return h;
}

bool sound(const SlopeResult& r) {
  double negative = 0, total = 0;
  for (const SliceResult& s : r.slices) total += std::fabs(s.S), negative += std::max(0.0, -s.S);
  return negative <= kNegativeStrength * total;
}

struct Trial {
  enum class Outcome { Admissible, WithoutMass, Constrained, NotConverged, Unsound };
  Outcome outcome = Outcome::Admissible;
  double factor = kInfinity;
  std::string reason;
};

class Search {
 public:
  Search(const SlopeModel& model, const SearchOptions& options) : slope_(model), options_(options) {
    check_options(options.analysis);
    const SurfaceConstraints& c = options.constraints;
    check(c.minimum_depth >= 0 && c.minimum_weight >= 0, "profondeur et poids minimaux positifs attendus");
    for (const std::vector<Point2>& zone : c.excluded_zones) check(zone.size() >= 3, "zone exclue : au moins trois sommets");
  }

  const PreparedSlope& slope() const { return slope_; }
  double best() const { return best_; }
  const SlipSurface& surface() const { return out_.surface; }
  bool stopped() const { return out_.interrupted; }
  void plan(std::size_t surfaces) { planned_ += static_cast<int>(surfaces); }

  std::vector<double> evaluate(const std::vector<SlipSurface>& surfaces, bool keep) {
    std::vector<double> factors(surfaces.size(), kInfinity);
    for (std::size_t from = 0; from < surfaces.size() && !stopped(); from += kBatch) {
      const std::size_t n = std::min(kBatch, surfaces.size() - from);
      std::vector<Trial> trials(n);
      parallel_for(n, options_.threads, [&](std::size_t i) { trials[i] = attempt(surfaces[from + i]); });
      for (std::size_t i = 0; i < n; ++i) {
        record(surfaces[from + i], trials[i], keep);
        factors[from + i] = trials[i].factor;
      }
      report();
    }
    return factors;
  }

  SearchResult finish() {
    check(best_ < kInfinity, "aucune surface admissible" + (reason_.empty() ? "" : " (" + reason_ + ")"));
    out_.result = analyse_prepared(slope_, out_.surface, options_.analysis);
    return std::move(out_);
  }

 private:
  Trial attempt(const SlipSurface& surface) const {
    Trial t;
    try {
      const SlidingMass mass = sliding_mass(slope_, surface, options_.analysis);
      if (!admissible(mass.sliced)) {
        t.outcome = Trial::Outcome::Constrained;
        t.reason = "contraintes géométriques";
        return t;
      }
      const SlopeResult result = analyse_sliding(slope_, surface, mass, options_.analysis);
      if (sound(result)) {
        t.factor = result.factor;
      } else {
        t.outcome = Trial::Outcome::Unsound;
        t.reason = "résistances négatives à la base";
      }
    } catch (const ConvergenceError& e) {
      t.outcome = Trial::Outcome::NotConverged;
      t.reason = e.what();
    } catch (const Error& e) {
      t.outcome = Trial::Outcome::WithoutMass;
      t.reason = e.what();
    }
    return t;
  }

  bool admissible(const SlicedMass& mass) const {
    const SurfaceConstraints& c = options_.constraints;
    if (largest_height(mass) < c.minimum_depth || mass.weight() < c.minimum_weight) return false;
    if (c.excluded_zones.empty()) return true;
    std::vector<Point2> line;
    for (const Slice& s : mass.slices) line.push_back(s.base_left);
    line.push_back(mass.slices.back().base_right);
    return std::none_of(c.excluded_zones.begin(), c.excluded_zones.end(),
                        [&](const std::vector<Point2>& zone) { return enters(line, zone); });
  }

  void record(const SlipSurface& surface, const Trial& t, bool keep) {
    ++out_.evaluated;
    switch (t.outcome) {
      case Trial::Outcome::Admissible: break;
      case Trial::Outcome::WithoutMass: ++out_.without_mass, reason_ = t.reason; return;
      case Trial::Outcome::Constrained: ++out_.constrained, reason_ = t.reason; return;
      case Trial::Outcome::NotConverged: ++out_.not_converged, reason_ = t.reason; return;
      case Trial::Outcome::Unsound: ++out_.unsound, reason_ = t.reason; return;
    }
    const bool better = t.factor < best_;
    if (keep || better) out_.candidates.push_back({surface, t.factor});
    if (better) best_ = t.factor, out_.surface = surface;
  }

  void report() {
    if (!options_.on_progress) return;
    const double factor = best_ < kInfinity ? best_ : kNotComputed;
    if (!options_.on_progress({out_.evaluated, std::max(planned_, out_.evaluated), factor})) out_.interrupted = true;
  }

  PreparedSlope slope_;
  const SearchOptions& options_;
  SearchResult out_;
  double best_ = kInfinity;
  int planned_ = 0;
  std::string reason_;
};

void check_range(const Range& r, const char* what) {
  check(std::isfinite(r.from) && std::isfinite(r.to) && r.to >= r.from && r.count >= 1,
        std::string(what) + " : bornes croissantes et au moins une valeur attendues");
}

double step_of(const Range& r) { return r.count > 1 ? (r.to - r.from) / (r.count - 1) : 0; }

void refine(Search& search, std::vector<double> at, std::vector<double> step, int halvings,
            const std::function<std::optional<SlipSurface>(const std::vector<double>&)>& surface) {
  constexpr int kMovesPerStep = 100;
  double best = search.best();
  for (int h = 0; h < halvings && !search.stopped(); ++h) {
    for (int move = 0; move < kMovesPerStep && !search.stopped(); ++move) {
      std::vector<std::vector<double>> points;
      std::vector<SlipSurface> surfaces;
      for (std::size_t k = 0; k < at.size(); ++k)
        for (const double sign : {-1.0, 1.0}) {
          if (step[k] == 0) continue;
          std::vector<double> p = at;
          p[k] += sign * step[k];
          if (const std::optional<SlipSurface> s = surface(p)) points.push_back(p), surfaces.push_back(*s);
        }
      const std::vector<double> F = search.evaluate(surfaces, false);
      const auto lowest = std::min_element(F.begin(), F.end());
      if (lowest == F.end() || !(*lowest < best)) break;
      best = *lowest;
      at = points[static_cast<std::size_t>(lowest - F.begin())];
    }
    for (double& s : step) s /= 2;
  }
}

double distance(const Point2& p, const std::array<Point2, 2>& line) {
  return std::fabs(cross(line[0], line[1], p)) / std::hypot(line[1].x - line[0].x, line[1].y - line[0].y);
}

double ground_at(const PreparedSlope& slope, double x) {
  return slope.columns.slabs()[slope.columns.slab_at(x)].ground().at(x);
}

std::vector<double> parameters(const SlipSurface& s) { return {s.centre.x, s.centre.y, s.centre.y - s.radius}; }

std::optional<SlipSurface> circle_of(const std::vector<double>& p) {
  if (p[1] <= p[2]) return std::nullopt;
  return circle({p[0], p[1]}, p[1] - p[2]);
}

SlipSurface convex_polyline(const PreparedSlope& slope, const std::vector<double>& position) {
  const std::size_t interior = position.size() - 3, n = interior + 1;
  const double x0 = position[0], x1 = position[1], L = x1 - x0;
  const double y0 = ground_at(slope, x0), y1 = ground_at(slope, x1);
  std::vector<double> sag(interior, 0);
  double largest = 0;
  for (std::size_t i = 0; i < interior; ++i) {
    const double s = static_cast<double>(i + 1) / static_cast<double>(n);
    for (std::size_t j = 0; j < interior; ++j) {
      const double t = static_cast<double>(j + 1) / static_cast<double>(n);
      sag[i] += position[3 + j] * (s <= t ? s * (1 - t) : t * (1 - s));
    }
    largest = std::max(largest, sag[i]);
  }
  std::vector<Point2> p{{x0, y0}};
  for (std::size_t i = 0; i < interior; ++i) {
    const double s = static_cast<double>(i + 1) / static_cast<double>(n);
    const double depth = largest > 0 ? position[2] * sag[i] / largest : 0;
    p.push_back({x0 + s * L, y0 + s * (y1 - y0) - depth});
  }
  p.push_back({x1, y1});
  return polyline(p);
}

bool convex(const std::vector<Point2>& p) {
  constexpr double kStraight = 1e-9;
  for (std::size_t i = 1; i + 1 < p.size(); ++i) {
    const double a = std::hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y);
    const double b = std::hypot(p[i + 1].x - p[i - 1].x, p[i + 1].y - p[i - 1].y);
    if (cross(p[i - 1], p[i], p[i + 1]) < -kStraight * a * b) return false;
  }
  return true;
}

std::optional<Point2> ray_to_ground(const PreparedSlope& slope, const Point2& p, double angle, double sign) {
  const SoilColumns& columns = slope.columns;
  const double t = std::tan(angle * kPi / 180);
  std::size_t k = columns.slab_at(p.x, sign < 0);
  if (columns.slabs()[k].ground().at(p.x) <= p.y + columns.tolerance()) return std::nullopt;
  for (;; sign > 0 ? ++k : --k) {
    const Slab& s = columns.slabs()[k];
    const Line& g = s.ground();
    const double end = sign > 0 ? s.x1 : s.x0;
    const double from = sign > 0 ? std::max(s.x0, p.x) : std::min(s.x1, p.x);
    const auto over = [&](double x) { return g.at(x) - p.y - t * std::fabs(x - p.x); };
    const double a = over(from), b = over(end);
    if (a <= 0) return Point2{from, p.y + t * std::fabs(from - p.x)};
    if (b <= 0) {
      const double x = from + (end - from) * a / (a - b);
      return Point2{x, g.at(x)};
    }
    if (sign > 0 ? k + 1 >= columns.slabs().size() : k == 0) return std::nullopt;
  }
}

void check_moment_axis(const SearchOptions& o, bool given) {
  check(given || (o.analysis.method != Method::Fellenius && o.analysis.method != Method::BishopSimplified),
        "Fellenius et Bishop demandent un axe des moments, que ces polylignes n'ont pas");
}

}

SearchResult search(const SlopeModel& model, const CircleGrid& family, const SearchOptions& options) {
  check_range(family.x, "centres en x");
  check_range(family.y, "centres en y");
  if (family.tangents.empty()) check_range(family.radius, "rayons");
  for (const auto& t : family.tangents)
    check(t[0].x != t[1].x || t[0].y != t[1].y, "ligne de tangence : deux points distincts attendus");
  Search s(model, options);
  std::vector<SlipSurface> circles;
  const auto add = [&](const Point2& centre, double radius) {
    if (radius > 0) circles.push_back(circle(centre, radius));
  };
  for (int j = 0; j < family.y.count; ++j)
    for (int i = 0; i < family.x.count; ++i) {
      const Point2 centre{family.x.at(i), family.y.at(j)};
      for (const auto& t : family.tangents) add(centre, distance(centre, t));
      if (!family.tangents.empty()) continue;
      for (int k = 0; k < family.radius.count; ++k) add(centre, family.radius.at(k));
    }
  s.plan(circles.size());
  s.evaluate(circles, true);
  if (s.best() < kInfinity && !family.tangents.empty()) {
    const SlipSurface best = s.surface();
    const auto line = *std::min_element(family.tangents.begin(), family.tangents.end(), [&](const auto& a, const auto& b) {
      return std::fabs(distance(best.centre, a) - best.radius) < std::fabs(distance(best.centre, b) - best.radius);
    });
    refine(s, {best.centre.x, best.centre.y}, {step_of(family.x), step_of(family.y)}, family.refinements,
           [&](const std::vector<double>& p) {
             return circle({p[0], p[1]}, distance({p[0], p[1]}, line));
           });
  } else if (s.best() < kInfinity) {
    refine(s, parameters(s.surface()), {step_of(family.x), step_of(family.y), step_of(family.radius)},
           family.refinements, circle_of);
  }
  return s.finish();
}

SearchResult search(const SlopeModel& model, const EntryExit& family, const SearchOptions& options) {
  check_range(family.left, "extrémités gauches");
  check_range(family.right, "extrémités droites");
  check(family.left.to < family.right.from, "les extrémités gauches doivent précéder les droites");
  check(family.radii >= 1, "au moins un rayon par couple d'extrémités attendu");
  Search s(model, options);
  check(family.left.from >= s.slope().columns.x_min() && family.right.to <= s.slope().columns.x_max(),
        "les extrémités doivent être sur le terrain du modèle");
  const auto surface = [&](const std::vector<double>& p) -> std::optional<SlipSurface> {
    if (!(p[2] > 0 && p[2] <= 1) || !(p[0] < p[1])) return std::nullopt;
    if (p[0] < s.slope().columns.x_min() || p[1] > s.slope().columns.x_max()) return std::nullopt;
    const Point2 a{p[0], ground_at(s.slope(), p[0])}, b{p[1], ground_at(s.slope(), p[1])};
    const double L = std::hypot(b.x - a.x, b.y - a.y), inclination = std::atan2(std::fabs(b.y - a.y), b.x - a.x);
    const double half = p[2] * (kPi / 2 - inclination), R = L / (2 * std::sin(half)), rise = R * std::cos(half);
    const Point2 normal{-(b.y - a.y) / L, (b.x - a.x) / L};
    return circle({(a.x + b.x) / 2 + rise * normal.x, (a.y + b.y) / 2 + rise * normal.y}, R);
  };
  std::vector<SlipSurface> circles;
  std::vector<std::vector<double>> points;
  for (int i = 0; i < family.left.count; ++i)
    for (int j = 0; j < family.right.count; ++j)
      for (int k = 1; k <= family.radii; ++k) {
        const std::vector<double> p{family.left.at(i), family.right.at(j), static_cast<double>(k) / family.radii};
        if (const std::optional<SlipSurface> c = surface(p)) circles.push_back(*c), points.push_back(p);
      }
  s.plan(circles.size());
  const std::vector<double> F = s.evaluate(circles, true);
  if (s.best() < kInfinity) {
    const auto lowest = static_cast<std::size_t>(std::min_element(F.begin(), F.end()) - F.begin());
    refine(s, points[lowest], {step_of(family.left), step_of(family.right), 1.0 / family.radii}, family.refinements,
           surface);
  }
  return s.finish();
}

SearchResult search(const SlopeModel& model, const BlockSearch& family, const SearchOptions& options) {
  check(!family.windows.empty(), "surfaces en blocs : au moins une fenêtre attendue");
  for (const BlockSearch::Window& w : family.windows) check_range(w.x, "fenêtre en x"), check_range(w.y, "fenêtre en y");
  for (const Range* r : {&family.left_angle, &family.right_angle}) {
    check_range(*r, "angles des extrémités");
    check(r->from > 0 && r->to < 90, "angles des extrémités dans ]0, 90[ degrés attendus");
  }
  check_moment_axis(options, false);
  Search s(model, options);
  std::vector<std::vector<Point2>> nodes{{}};
  for (const BlockSearch::Window& w : family.windows) {
    std::vector<std::vector<Point2>> longer;
    for (const std::vector<Point2>& p : nodes)
      for (int j = 0; j < w.y.count; ++j)
        for (int i = 0; i < w.x.count; ++i) {
          const Point2 q{w.x.at(i), w.y.at(j)};
          if (!p.empty() && q.x <= p.back().x) continue;
          longer.push_back(p);
          longer.back().push_back(q);
        }
    nodes = std::move(longer);
  }
  std::vector<SlipSurface> surfaces;
  for (const std::vector<Point2>& inner : nodes)
    for (int i = 0; i < family.left_angle.count; ++i)
      for (int j = 0; j < family.right_angle.count; ++j) {
        std::vector<Point2> p = inner;
        if (const auto a = ray_to_ground(s.slope(), inner.front(), family.left_angle.at(i), -1)) p.insert(p.begin(), *a);
        else if (i > 0) continue;
        if (const auto b = ray_to_ground(s.slope(), inner.back(), family.right_angle.at(j), 1)) p.push_back(*b);
        else if (j > 0) continue;
        if (p.size() >= 2) surfaces.push_back(polyline(p));
      }
  s.plan(surfaces.size());
  s.evaluate(surfaces, true);
  return s.finish();
}

SearchResult search(const SlopeModel& model, const VertexSearch& family, const SearchOptions& options) {
  check(family.vertices >= 3, "au moins trois sommets attendus");
  check(family.passes >= 1 && family.tolerance >= 0, "nombre de passes positif et tolérance positive attendus");
  check(family.start.side_angles.empty(), "surface de départ sans faces inclinées attendue");
  const std::optional<Point2> axis =
      family.start.kind == SlipSurface::Kind::Circle ? family.start.centre : family.start.moment_axis;
  check_moment_axis(options, axis.has_value());
  Search s(model, options);
  const SlicedMass first = slice_mass(s.slope(), family.start, {options.analysis.slices, std::nullopt, {}});
  const double x0 = first.slices.front().base_left.x, x1 = first.slices.back().base_right.x;
  const int n = family.vertices - 1;
  std::vector<Point2> p;
  for (int i = 0; i <= n; ++i) {
    const double x = i == n ? x1 : x0 + (x1 - x0) * i / n;
    const auto slice = std::find_if(first.slices.begin(), first.slices.end() - 1,
                                    [x](const Slice& q) { return x <= q.base_right.x; });
    const double w = (x - slice->base_left.x) / (slice->base_right.x - slice->base_left.x);
    p.push_back({x, slice->base_left.y + w * (slice->base_right.y - slice->base_left.y)});
  }
  const auto evaluate = [&](const std::vector<Point2>& points) {
    if (!convex(points)) return kInfinity;
    for (std::size_t i = 1; i < points.size(); ++i)
      if (points[i].x <= points[i - 1].x) return kInfinity;
    SlipSurface surface = polyline(points);
    surface.moment_axis = axis;
    return s.evaluate({surface}, false).front();
  };
  const auto moved = [&](std::vector<Point2> points, std::size_t i, double dx, double dy) {
    points[i].x = std::clamp(points[i].x + dx, s.slope().columns.x_min(), s.slope().columns.x_max());
    const bool end = i == 0 || i + 1 == points.size();
    points[i].y = end ? ground_at(s.slope(), points[i].x) : points[i].y + dy;
    return points;
  };
  s.plan(static_cast<std::size_t>(family.passes) * p.size() * 2);
  s.evaluate({family.start}, false);
  double best = evaluate(p);
  Random random(family.seed);
  const double step = kFirstStep * (x1 - x0) / n;
  std::vector<double> length(p.size(), step);
  int stalled = 0;
  for (int pass = 0; pass < family.passes && stalled < kStalled && !s.stopped(); ++pass) {
    const std::vector<Point2> before = p;
    const double at_start = best;
    for (std::size_t i = 0; i < p.size(); ++i) {
      const double dx = random.symmetric() * length[i], dy = random.symmetric() * length[i];
      bool gained = false;
      for (const double sign : {1.0, -1.0}) {
        const std::vector<Point2> q = moved(p, i, sign * dx, sign * dy);
        const double F = evaluate(q);
        if (!(F < best)) continue;
        best = F, p = q, gained = true;
        break;
      }
      length[i] = std::max(length[i] * (gained ? kStepGrowth : kStepReduction), kSmallestStep * step);
    }
    while (best < at_start && !s.stopped()) {
      std::vector<Point2> q = p;
      for (std::size_t i = 0; i < p.size(); ++i) q = moved(q, i, p[i].x - before[i].x, p[i].y - before[i].y);
      const double F = evaluate(q);
      if (!(F < best)) break;
      best = F, p = q;
    }
    stalled = best < at_start * (1 - family.tolerance) || at_start == kInfinity ? 0 : stalled + 1;
  }
  return s.finish();
}

SearchResult search(const SlopeModel& model, const SwarmSearch& family, const SearchOptions& options) {
  check_range(family.left, "extrémités gauches");
  check_range(family.right, "extrémités droites");
  check(family.left.to < family.right.from, "les extrémités gauches doivent précéder les droites");
  check(std::isfinite(family.depth) && family.depth > 0, "profondeur maximale positive attendue");
  check(family.vertices >= 3 && family.particles >= 2 && family.generations >= 1,
        "au moins trois sommets, deux particules et une génération attendus");
  check_moment_axis(options, false);
  Search s(model, options);
  check(family.left.from >= s.slope().columns.x_min() && family.right.to <= s.slope().columns.x_max(),
        "les extrémités doivent être sur le terrain du modèle");
  std::vector<double> low{family.left.from, family.right.from, 0}, high{family.left.to, family.right.to, family.depth};
  low.resize(static_cast<std::size_t>(family.vertices) + 1, 0);
  high.resize(low.size(), 1);
  const auto particles = static_cast<std::size_t>(family.particles);
  s.plan(particles * static_cast<std::size_t>(family.generations));
  Random random(family.seed);
  std::vector<std::vector<double>> x(particles, low), v(particles, std::vector<double>(low.size(), 0));
  for (std::vector<double>& p : x)
    for (std::size_t k = 0; k < p.size(); ++k) p[k] = low[k] + random.unit() * (high[k] - low[k]);
  std::vector<std::vector<double>> own = x;
  std::vector<double> own_factor(particles, kInfinity);
  std::size_t leader = 0;
  for (int g = 0; g < family.generations && !s.stopped(); ++g) {
    std::vector<SlipSurface> surfaces;
    for (const std::vector<double>& p : x) surfaces.push_back(convex_polyline(s.slope(), p));
    const std::vector<double> F = s.evaluate(surfaces, false);
    for (std::size_t i = 0; i < particles; ++i)
      if (F[i] < own_factor[i]) own_factor[i] = F[i], own[i] = x[i];
    leader = static_cast<std::size_t>(std::min_element(own_factor.begin(), own_factor.end()) - own_factor.begin());
    for (std::size_t i = 0; i < particles; ++i)
      for (std::size_t k = 0; k < low.size(); ++k) {
        const double range = high[k] - low[k];
        v[i][k] = kInertia * v[i][k] + kAttraction * random.unit() * (own[i][k] - x[i][k]) +
                  kAttraction * random.unit() * (own[leader][k] - x[i][k]);
        v[i][k] = std::clamp(v[i][k], -kLargestVelocity * range, kLargestVelocity * range);
        x[i][k] = std::clamp(x[i][k] + v[i][k], low[k], high[k]);
      }
  }
  return s.finish();
}

}
