#include "grain/geo/cyclic_clay.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <functional>
#include <limits>

#include "grain/core.h"

namespace grain::geo {

namespace {

[[noreturn]] void refuse(const std::string& message) { throw Error("argile sous cycles : " + message); }

void require(bool condition, const char* message) {
  if (!condition) refuse(message);
}

bool finite(double v) { return std::isfinite(v); }

double mix(double a, double b, double share) { return a + share * (b - a); }

double contour_stress(const StrainContour& c, double log_cycles) {
  for (std::size_t i = 1; i < c.cycles.size(); ++i) {
    const double end = std::log10(c.cycles[i]);
    if (log_cycles <= end) {
      const double start = std::log10(c.cycles[i - 1]);
      return mix(c.stress_ratio[i - 1], c.stress_ratio[i], (log_cycles - start) / (end - start));
    }
  }
  return c.stress_ratio.back();
}

std::vector<double> breaks_of(const CyclicContours& c) {
  std::vector<double> out;
  for (const StrainContour& contour : c.contours)
    for (double n : contour.cycles) out.push_back(std::log10(n));
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

double failure_strain(const CyclicContours& c) { return c.contours.back().strain; }

void validate_storm(const std::vector<LoadParcel>& storm) {
  require(!storm.empty(), "la tempête n'a aucun palier de charge");
  double previous = 0;
  for (const LoadParcel& p : storm) {
    require(finite(p.load_ratio) && p.load_ratio > previous, "les rapports F / F_max doivent être > 0 et croissants");
    require(finite(p.cycles) && p.cycles >= 1, "le nombre de cycles d'un palier doit être au moins 1");
    previous = p.load_ratio;
  }
  require(std::abs(previous - 1) < 1e-9, "le dernier palier doit être celui de la charge la plus forte, F / F_max = 1");
}

}

void validate_cyclic_contours(const CyclicContours& c) {
  require(c.contours.size() >= 2, "il faut au moins deux contours, celui de la déformation nulle et celui de la rupture");
  double strain = -1;
  for (const StrainContour& contour : c.contours) {
    require(finite(contour.strain) && contour.strain > strain, "les déformations des contours doivent être croissantes");
    strain = contour.strain;
    require(contour.cycles.size() == contour.stress_ratio.size() && !contour.cycles.empty(),
            "chaque contour a autant de contraintes que de nombres de cycles");
    require(contour.cycles.front() == 1, "chaque contour commence à N = 1");
    for (std::size_t i = 0; i < contour.cycles.size(); ++i) {
      require(finite(contour.cycles[i]) && finite(contour.stress_ratio[i]), "valeur non finie dans un contour");
      require(i == 0 || contour.cycles[i] > contour.cycles[i - 1], "les nombres de cycles d'un contour doivent être croissants");
    }
  }
  const StrainContour& first = c.contours.front();
  require(first.strain == 0 && std::all_of(first.stress_ratio.begin(), first.stress_ratio.end(), [](double t) { return t == 0; }),
          "le premier contour est celui d'une déformation et d'une contrainte nulles");
  for (double n : breaks_of(c))
    for (std::size_t k = 1; k < c.contours.size(); ++k)
      require(contour_stress(c.contours[k], n) > contour_stress(c.contours[k - 1], n), "deux contours se croisent");
}

std::optional<double> cyclic_strain(const CyclicContours& c, double stress_ratio, double cycles) {
  const double n = std::log10(cycles);
  double below = 0;
  for (std::size_t k = 1; k < c.contours.size(); ++k) {
    const double above = contour_stress(c.contours[k], n);
    if (stress_ratio <= above) return mix(c.contours[k - 1].strain, c.contours[k].strain, (stress_ratio - below) / (above - below));
    below = above;
  }
  return std::nullopt;
}

std::optional<double> cycles_to_strain(const CyclicContours& c, double stress_ratio, double strain) {
  if (strain > failure_strain(c)) return std::nullopt;
  std::size_t k = 1;
  while (c.contours[k].strain < strain) ++k;
  const double share = (strain - c.contours[k - 1].strain) / (c.contours[k].strain - c.contours[k - 1].strain);
  const auto line = [&](double n) { return mix(contour_stress(c.contours[k - 1], n), contour_stress(c.contours[k], n), share); };
  const std::vector<double> breaks = breaks_of(c);
  if (line(breaks.front()) <= stress_ratio) return 1.0;
  for (std::size_t i = 1; i < breaks.size(); ++i) {
    const double start = line(breaks[i - 1]), end = line(breaks[i]);
    if (end <= stress_ratio) return std::pow(10, mix(breaks[i - 1], breaks[i], (start - stress_ratio) / (start - end)));
  }
  return std::nullopt;
}

StrainAccumulation accumulate_strain(const CyclicContours& c, const std::vector<LoadParcel>& storm, double scale) {
  validate_cyclic_contours(c);
  validate_storm(storm);
  require(finite(scale) && scale > 0, "le facteur d'échelle doit être > 0");
  StrainAccumulation out;
  out.scale = scale;
  double strain = 0, first_cycle = 0;
  for (const LoadParcel& parcel : storm) {
    ParcelAccumulation done;
    done.stress_ratio = scale * parcel.load_ratio;
    const std::optional<double> first = cyclic_strain(c, done.stress_ratio, 1);
    if (!first) { out.failed = true; return out; }
    if (!out.parcels.empty()) {
      done.start_strain = strain + *first - first_cycle;
      const std::optional<double> start = cycles_to_strain(c, done.stress_ratio, done.start_strain);
      if (!start) {
        if (done.start_strain > failure_strain(c)) { out.failed = true; return out; }
        done.start_cycles = std::pow(10, breaks_of(c).back());
      } else {
        done.start_cycles = *start;
      }
    }
    done.end_cycles = done.start_cycles + parcel.cycles;
    const std::optional<double> end = cyclic_strain(c, done.stress_ratio, done.end_cycles);
    if (!end) { out.failed = true; return out; }
    done.end_strain = std::max(*end, done.start_strain);
    strain = done.end_strain;
    first_cycle = *first;
    out.parcels.push_back(done);
  }
  return out;
}

StrainAccumulation storm_at_failure(const CyclicContours& c, const std::vector<LoadParcel>& storm) {
  validate_cyclic_contours(c);
  validate_storm(storm);
  constexpr int kScan = 200;
  constexpr int kBisections = 60;
  const double most = c.contours.back().stress_ratio.front();
  const auto fails = [&](double scale) { return accumulate_strain(c, storm, scale).failed; };
  double stands = 0, falls = most * (1 + 1e-9);
  for (int i = 1; i <= kScan; ++i) {
    const double scale = most * i / kScan;
    if (fails(scale)) { falls = scale; break; }
    stands = scale;
  }
  for (int i = 0; i < kBisections; ++i) {
    const double middle = (stands + falls) / 2;
    (fails(middle) ? falls : stands) = middle;
  }
  return accumulate_strain(c, storm, stands);
}

namespace {

using Point = std::array<double, 2>;
Point operator-(const Point& a, const Point& b) { return {a[0] - b[0], a[1] - b[1]}; }
double cross(const Point& a, const Point& b) { return a[0] * b[1] - a[1] * b[0]; }

std::size_t zero_of(const ContourDiagram& d) {
  return static_cast<std::size_t>(std::find(d.average_strain.begin(), d.average_strain.end(), 0.0) - d.average_strain.begin());
}

std::optional<Point> cell_coordinates(const Point& p, const Point& a, const Point& b, const Point& c, const Point& d) {
  constexpr double kEdge = 1e-9;
  const Point e = b - a, f = c - a, g = {a[0] - b[0] - c[0] + d[0], a[1] - b[1] - c[1] + d[1]}, h = p - a;
  const double k2 = cross(g, f), k1 = cross(e, f) + cross(h, g), k0 = cross(h, e);
  const double size = std::abs(k2) + std::abs(k1) + std::abs(k0);
  std::array<double, 2> roots{};
  int count = 0;
  if (std::abs(k2) <= 1e-12 * size) {
    if (k1 != 0) roots[count++] = -k0 / k1;
  } else if (const double disc = k1 * k1 - 4 * k2 * k0; disc >= 0) {
    const double q = -(k1 + std::copysign(std::sqrt(disc), k1)) / 2;
    roots[count++] = q / k2;
    if (q != 0) roots[count++] = k0 / q;
  }
  for (int i = 0; i < count; ++i) {
    const double v = roots[i];
    if (v < -kEdge || v > 1 + kEdge) continue;
    const Point along = {e[0] + g[0] * v, e[1] + g[1] * v};
    const int axis = std::abs(along[0]) > std::abs(along[1]) ? 0 : 1;
    if (along[axis] == 0) continue;
    const double u = (h[axis] - f[axis] * v) / along[axis];
    if (u >= -kEdge && u <= 1 + kEdge) return Point{std::clamp(u, 0.0, 1.0), std::clamp(v, 0.0, 1.0)};
  }
  return std::nullopt;
}

std::optional<Point> strains_at(const ContourDiagram& d, const Point& p) {
  for (std::size_t i = 1; i < d.average_strain.size(); ++i)
    for (std::size_t j = 1; j < d.cyclic_strain.size(); ++j)
      if (const auto uv = cell_coordinates(p, d.nodes[i - 1][j - 1], d.nodes[i][j - 1], d.nodes[i - 1][j], d.nodes[i][j]))
        return Point{mix(d.average_strain[i - 1], d.average_strain[i], (*uv)[0]), mix(d.cyclic_strain[j - 1], d.cyclic_strain[j], (*uv)[1])};
  return std::nullopt;
}

std::vector<Point> failure_edge(const ContourDiagram& d) {
  std::vector<Point> out;
  if (d.average_strain.front() < 0) out = d.nodes.front();
  else out.push_back(d.nodes.front().back());
  for (std::size_t i = 1; i < d.nodes.size(); ++i) out.push_back(d.nodes[i].back());
  for (std::size_t j = d.cyclic_strain.size() - 1; j-- > 0;) out.push_back(d.nodes.back()[j]);
  return out;
}

}

void validate_contour_diagram(const ContourDiagram& d) {
  require(finite(d.cycles) && d.cycles >= 1, "le nombre de cycles d'un diagramme doit être au moins 1");
  const auto increasing = [](const std::vector<double>& v) {
    return v.size() >= 2 && std::all_of(v.begin(), v.end(), finite) && std::adjacent_find(v.begin(), v.end(), std::greater_equal<>()) == v.end();
  };
  require(increasing(d.average_strain), "les déformations moyennes d'un diagramme doivent être croissantes, au moins deux");
  require(increasing(d.cyclic_strain) && d.cyclic_strain.front() == 0, "les déformations cycliques d'un diagramme doivent croître depuis 0, au moins deux");
  require(zero_of(d) < d.average_strain.size(), "un diagramme doit avoir le contour de la déformation moyenne nulle");
  require(d.average_strain.back() > 0, "un diagramme doit avoir un contour de déformation moyenne > 0");
  require(d.nodes.size() == d.average_strain.size(), "un diagramme a une ligne de nœuds par contour de déformation moyenne");
  for (const auto& line : d.nodes) {
    require(line.size() == d.cyclic_strain.size(), "un diagramme a un nœud par couple de contours");
    for (const Point& p : line) require(finite(p[0]) && finite(p[1]), "valeur non finie dans un diagramme");
    require(line.front()[1] == 0, "la contrainte cyclique est nulle sur le contour de la déformation cyclique nulle");
  }
}

ContourDiagram diagram_at(const std::vector<ContourDiagram>& diagrams, double cycles) {
  require(!diagrams.empty(), "aucun diagramme de contours");
  for (const ContourDiagram& d : diagrams) {
    validate_contour_diagram(d);
    require(d.average_strain == diagrams.front().average_strain && d.cyclic_strain == diagrams.front().cyclic_strain,
            "les diagrammes à interpoler doivent avoir les mêmes contours");
  }
  for (std::size_t i = 1; i < diagrams.size(); ++i) require(diagrams[i].cycles > diagrams[i - 1].cycles, "les diagrammes doivent être donnés par nombre de cycles croissant");
  for (std::size_t i = 0; i < diagrams.size(); ++i) {
    if (diagrams[i].cycles == cycles) return diagrams[i];
    if (i == 0 || !(diagrams[i - 1].cycles < cycles && cycles < diagrams[i].cycles)) continue;
    const ContourDiagram &before = diagrams[i - 1], &after = diagrams[i];
    const double share = std::log(cycles / before.cycles) / std::log(after.cycles / before.cycles);
    ContourDiagram out = before;
    out.cycles = cycles;
    for (std::size_t a = 0; a < out.nodes.size(); ++a)
      for (std::size_t b = 0; b < out.nodes[a].size(); ++b)
        for (int k : {0, 1}) out.nodes[a][b][k] = mix(before.nodes[a][b][k], after.nodes[a][b][k], share);
    return out;
  }
  char text[200];
  std::snprintf(text, sizeof text, "%.4g cycles : hors des diagrammes donnés, de %.4g à %.4g cycles", cycles, diagrams.front().cycles, diagrams.back().cycles);
  refuse(text);
}

double mobilisation_in_place(const ContourDiagram& d) {
  validate_contour_diagram(d);
  return d.nodes[zero_of(d)][0][0];
}

std::vector<ContourPoint> contour_path(const ContourDiagram& d, double slope, int steps) {
  validate_contour_diagram(d);
  require(!std::isnan(slope), "la pente d'un chemin de contrainte doit être un nombre");
  require(steps >= 1, "un chemin de contrainte a au moins un pas");
  const Point start = d.nodes[zero_of(d)][0];
  Point direction = std::isinf(slope) ? Point{0, 1} : Point{slope < 0 ? -1.0 : 1.0, std::abs(slope)};
  const double length = std::hypot(direction[0], direction[1]);
  direction = {direction[0] / length, direction[1] / length};
  const std::vector<Point> edge = failure_edge(d);
  double reach = std::numeric_limits<double>::infinity();
  for (std::size_t i = 1; i < edge.size(); ++i) {
    const Point side = edge[i] - edge[i - 1], away = edge[i - 1] - start;
    const double det = cross(direction, side);
    if (det == 0) continue;
    const double s = cross(away, side) / det, t = cross(away, direction) / det;
    if (s > 0 && t >= -1e-12 && t <= 1 + 1e-12) reach = std::min(reach, s);
  }
  require(std::isfinite(reach), "le chemin de contrainte sort du diagramme sans atteindre un contour de rupture");
  std::vector<ContourPoint> out(static_cast<std::size_t>(steps) + 1);
  out[0].average_stress = start[0];
  for (int k = 1; k <= steps; ++k) {
    const double s = reach * k / steps;
    const Point p = {start[0] + s * direction[0], start[1] + s * direction[1]};
    const std::optional<Point> strains = strains_at(d, p);
    require(strains.has_value(), "le chemin de contrainte sort des mailles du diagramme avant la rupture");
    out[k] = {p[0], p[1], (*strains)[0], (*strains)[1]};
  }
  return out;
}

std::vector<StressStrainPoint> stress_strain_curve(const std::vector<ContourPoint>& path, CyclicCurve type, bool extension) {
  const double sign = extension ? -1 : 1;
  std::vector<StressStrainPoint> out;
  for (const ContourPoint& p : path) {
    StressStrainPoint q;
    if (type != CyclicCurve::Average) q = {p.cyclic_strain, p.cyclic_stress};
    if (type != CyclicCurve::Cyclic) q = {q.strain + sign * p.average_strain, q.stress + sign * p.average_stress};
    out.push_back(q);
  }
  return out;
}

double cyclic_clay_stress(double strain, double shear_modulus, double strength, double gamma_f, double tau_0) {
  constexpr int kBisections = 60;
  const double range = strength - tau_0, plastic = gamma_f - strength / shear_modulus;
  const auto kappa = [](double root) { return 2 * root / (1 + root * root); };
  const auto strain_of = [&](double root) { return kappa(root) * range / shear_modulus + root * root * plastic; };
  if (strain >= strain_of(1)) return strength;
  double low = 0, high = 1;
  for (int i = 0; i < kBisections; ++i) {
    const double middle = (low + high) / 2;
    (strain_of(middle) < strain ? low : high) = middle;
  }
  return tau_0 + kappa((low + high) / 2) * range;
}

namespace {

struct Minimum {
  double at = 0, value = std::numeric_limits<double>::infinity();
};
Minimum minimise(const std::function<double(double)>& f, double low, double high) {
  constexpr int kScan = 48, kSections = 50;
  const double step = std::log(high / low) / kScan;
  int best = 0;
  Minimum out;
  for (int i = 0; i <= kScan; ++i) {
    const double x = low * std::exp(step * i), value = f(x);
    if (value < out.value) { out = {x, value}; best = i; }
  }
  constexpr double kGolden = 0.6180339887498949;
  double a = step * std::max(best - 1, 0), b = step * std::min(best + 1, kScan);
  double c = b - kGolden * (b - a), d = a + kGolden * (b - a);
  double fc = f(low * std::exp(c)), fd = f(low * std::exp(d));
  for (int i = 0; i < kSections; ++i) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - kGolden * (b - a); fc = f(low * std::exp(c)); }
    else { a = c; c = d; fc = fd; d = a + kGolden * (b - a); fd = f(low * std::exp(d)); }
  }
  const double x = low * std::exp((a + b) / 2), value = f(x);
  return value < out.value ? Minimum{x, value} : out;
}

struct TestCurve {
  const std::vector<StressStrainPoint>& points;
  double strength, tau_0;

  double gaps(double shear_modulus, double gamma_f) const {
    double sum = 0;
    for (std::size_t i = 1; i < points.size(); ++i) {
      const double gap = cyclic_clay_stress(points[i].strain, shear_modulus, strength, gamma_f, tau_0) - points[i].stress;
      sum += gap * gap;
    }
    return sum;
  }
  Minimum failure_strain(double shear_modulus) const {
    constexpr double kLeast = 1e-4, kMost = 1;
    const double elastic = strength / shear_modulus;
    Minimum best = minimise([&](double plastic) { return gaps(shear_modulus, elastic + plastic); }, kLeast, kMost);
    best.at += elastic;
    return best;
  }
};

TestCurve test_curve(const CyclicTest& test) {
  require(test.curve.size() >= 3, "une courbe d'essai a au moins deux points après l'état en place");
  require(test.curve.front().strain == 0, "une courbe d'essai part d'une déformation nulle");
  for (std::size_t i = 0; i < test.curve.size(); ++i) {
    require(finite(test.curve[i].strain) && finite(test.curve[i].stress), "valeur non finie dans une courbe d'essai");
    require(i == 0 || test.curve[i].strain >= test.curve[i - 1].strain, "les déformations d'une courbe d'essai doivent être croissantes");
  }
  const double strength = test.curve.back().stress, tau_0 = test.curve.front().stress;
  require(strength > 0 && strength > tau_0, "une courbe d'essai finit à une résistance > 0, au-dessus de l'état en place");
  return {test.curve, strength, tau_0};
}

}

CyclicClayFit fit_cyclic_clay(const CyclicTest& compression, const CyclicTest& simple_shear, const CyclicTest& extension,
                              std::optional<double> shear_modulus) {
  const std::array<TestCurve, 3> tests{test_curve(compression), test_curve(simple_shear), test_curve(extension)};
  require(std::abs(tests[0].tau_0 + tests[2].tau_0) <= 1e-9 * tests[0].strength,
          "les courbes de compression et d'extension doivent partir du même état en place, de contraintes opposées");
  require(!shear_modulus || (finite(*shear_modulus) && *shear_modulus > 0), "le module G / s_u doit être > 0");
  const auto gaps = [&](double modulus) {
    double sum = 0;
    for (const TestCurve& t : tests) sum += t.failure_strain(modulus).value;
    return sum;
  };
  constexpr double kLeast = 10, kMost = 2e4;
  const Minimum best = shear_modulus ? Minimum{*shear_modulus, gaps(*shear_modulus)} : minimise(gaps, kLeast, kMost);
  CyclicClayFit out;
  out.shear_modulus = best.at;
  out.strength_compression = tests[0].strength;
  out.strength_simple_shear = tests[1].strength;
  out.strength_extension = tests[2].strength;
  out.gamma_f_compression = tests[0].failure_strain(best.at).at;
  out.gamma_f_simple_shear = tests[1].failure_strain(best.at).at;
  out.gamma_f_extension = tests[2].failure_strain(best.at).at;
  out.tau_0 = tests[0].tau_0;
  std::size_t count = 0;
  for (const TestCurve& t : tests) count += t.points.size() - 1;
  out.gap = std::sqrt(best.value / static_cast<double>(count));
  return out;
}

CyclicNgiAdp ngi_adp_of(const CyclicClayFit& fit, double compression_ratio) {
  require(compression_ratio > 0 && compression_ratio < 1, "le rapport s_u^C / s_u^A doit être compris entre 0 et 1");
  CyclicNgiAdp out;
  const double s_A = fit.strength_compression / compression_ratio;
  out.active_strength = s_A;
  out.ngi_adp.shear_modulus_ratio = fit.shear_modulus / s_A;
  out.ngi_adp.gamma_f_compression = fit.gamma_f_compression;
  out.ngi_adp.gamma_f_extension = fit.gamma_f_extension;
  out.ngi_adp.gamma_f_simple_shear = fit.gamma_f_simple_shear;
  out.ngi_adp.passive_ratio = (fit.strength_extension - fit.strength_compression) / s_A + 1;
  out.ngi_adp.simple_shear_ratio = fit.strength_simple_shear / s_A;
  out.ngi_adp.compression_ratio = compression_ratio;
  out.ngi_adp.mobilisation = fit.tau_0 / s_A;
  return out;
}

namespace {

constexpr double kPercent = 0.01;

class Reader {
 public:
  explicit Reader(std::string_view text) : text_(text) {}

  bool at_end() {
    while (at_ < text_.size() && blank(text_[at_])) skip();
    return at_ >= text_.size();
  }
  void skip_line() {
    while (at_ < text_.size() && text_[at_] != '\n') ++at_;
    if (at_ < text_.size()) skip();
  }
  double number(const char* what) {
    if (at_end()) refuse_here(std::string("fin du fichier, il manque ") + what);
    double value = 0;
    const char* begin = text_.data() + at_;
    const auto [end, error] = std::from_chars(begin, text_.data() + text_.size(), value);
    if (error != std::errc{} || !finite(value)) refuse_here(std::string("nombre attendu : ") + what);
    at_ += static_cast<std::size_t>(end - begin);
    return value;
  }
  int count(const char* what, int least, int most) {
    const double value = number(what);
    if (value != std::floor(value) || value < least || value > most)
      refuse_here(std::string(what) + " doit être un entier de " + std::to_string(least) + " à " + std::to_string(most));
    return static_cast<int>(value);
  }
  [[noreturn]] void refuse_here(const std::string& message) const { refuse("fichier de contours, ligne " + std::to_string(line_) + " : " + message); }

 private:
  static bool blank(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ';' || c == ','; }
  void skip() {
    if (text_[at_] == '\n') ++line_;
    ++at_;
  }
  std::string_view text_;
  std::size_t at_ = 0;
  int line_ = 1;
};

constexpr int kMostContours = 150;
constexpr int kMostPoints = 10000;

}

CyclicContours read_cyclic_contours(std::string_view text) {
  Reader in(text);
  in.skip_line();
  CyclicContours out;
  while (!in.at_end()) {
    if (out.contours.size() == kMostContours) in.refuse_here("plus de " + std::to_string(kMostContours) + " contours");
    StrainContour contour;
    contour.strain = in.number("la déformation d'un contour") * kPercent;
    const int points = in.count("le nombre de points d'un contour", 1, kMostPoints);
    for (int i = 0; i < points; ++i) {
      contour.stress_ratio.push_back(in.number("une contrainte cyclique"));
      contour.cycles.push_back(in.number("un nombre de cycles"));
    }
    out.contours.push_back(std::move(contour));
  }
  validate_cyclic_contours(out);
  return out;
}

ContourDiagrams read_contour_diagrams(std::string_view text) {
  Reader in(text);
  ContourDiagrams out;
  const int count = in.count("le nombre de diagrammes", 1, kMostContours);
  for (int n = 0; n < count; ++n) {
    ContourDiagram d;
    d.cycles = in.number("le nombre de cycles d'un diagramme");
    const int number = in.count("le numéro d'un diagramme", 1, 2 * kMostContours);
    const int averages = in.count("le nombre de contours de déformation moyenne", 2, kMostContours);
    const int cyclics = in.count("le nombre de contours de déformation cyclique", 2, kMostContours);
    d.average_strain.assign(averages, 0);
    d.cyclic_strain.assign(cyclics, 0);
    d.nodes.assign(averages, std::vector<Point>(cyclics));
    for (int j = 0; j < cyclics; ++j)
      for (int i = 0; i < averages; ++i) {
        if (in.count("le rang du contour cyclique", 1, cyclics) != j + 1 || in.count("le rang du contour moyen", 1, averages) != i + 1)
          in.refuse_here("les nœuds doivent se suivre par contour cyclique, puis par contour moyen");
        const double cyclic = in.number("une déformation cyclique") * kPercent, average = in.number("une déformation moyenne") * kPercent;
        if (i == 0) d.cyclic_strain[j] = cyclic;
        if (j == 0) d.average_strain[i] = average;
        if (cyclic != d.cyclic_strain[j] || average != d.average_strain[i]) in.refuse_here("la déformation change le long d'un contour");
        d.nodes[i][j][0] = in.number("une contrainte moyenne");
        d.nodes[i][j][1] = in.number("une contrainte cyclique");
      }
    validate_contour_diagram(d);
    (number % 2 ? out.triaxial : out.simple_shear).push_back(std::move(d));
  }
  if (!in.at_end()) in.refuse_here("données en trop après le dernier diagramme");
  for (auto* kind : {&out.triaxial, &out.simple_shear})
    std::sort(kind->begin(), kind->end(), [](const ContourDiagram& a, const ContourDiagram& b) { return a.cycles < b.cycles; });
  return out;
}

}
