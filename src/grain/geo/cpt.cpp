#include "grain/geo/cpt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kNotDefined = std::numeric_limits<double>::quiet_NaN();
constexpr double kPa = 100e3;
constexpr double kQuartz = 2.65;
constexpr int kFirstDrainedZone = 5, kLastDrainedZone = 8;
constexpr double kStiffFriction = 1.5, kStiffClayFriction = 4.5;
constexpr double kModulusIndex = 2.2, kModulusLargest = 14;
constexpr double kPermeabilityIndex = 3.27, kPermeabilitySmallest = 1, kPermeabilityLargest = 4;
constexpr double kCleanSandIndex = 1.6, kDensityConstant = 350;
constexpr double kOcrLargestResistance = 20;
constexpr double kPoisson = 0.3;

[[noreturn]] void refuse(const std::string& message) { throw Error("essai CPT : " + message); }

bool drained_zone(int zone) { return zone >= kFirstDrainedZone && zone <= kLastDrainedZone; }
double index_of(double Q_tn, double F_r) { return std::hypot(3.47 - std::log10(Q_tn), 1.22 + std::log10(F_r)); }
double exponent_of(double I_c, double sigma_v_eff) { return std::min(1.0, 0.381 * I_c + 0.05 * sigma_v_eff / kPa - 0.15); }
double normalised(const CptPoint& p, double n) { return p.q_n / kPa * std::pow(kPa / p.sigma_v_eff, n); }

void check(const CptSettings& s) {
  if (!std::isfinite(s.water_depth)) refuse("la profondeur de la nappe est attendue");
  if (s.unit_weight && !(*s.unit_weight > 0 && std::isfinite(*s.unit_weight))) refuse("le poids volumique doit être positif");
  if (!(s.specific_gravity > 1) || !std::isfinite(s.specific_gravity)) refuse("la densité des grains doit dépasser 1");
  if (!(s.gamma_w > 0) || !std::isfinite(s.gamma_w)) refuse("le poids volumique de l'eau doit être positif");
  if (!(s.N_kt > 0) || !std::isfinite(s.N_kt)) refuse("le facteur de cône N_kt doit être positif");
  if (!(s.k_OCR > 0) || !std::isfinite(s.k_OCR)) refuse("le facteur k de surconsolidation doit être positif");
  if (!(s.min_thickness > 0) || !std::isfinite(s.min_thickness)) refuse("l'épaisseur minimale d'une couche doit être positive");
}

std::optional<double> correlated_weight(double f_s, double q_t, const CptSettings& s) {
  if (!(f_s > 0) || !(q_t > 0)) return std::nullopt;
  const double ratio = (0.27 * std::log10(100 * f_s / q_t) + 0.36 * std::log10(q_t / kPa) + 1.236) * s.specific_gravity / kQuartz;
  return s.gamma_w * std::max(1.0, ratio);
}

std::vector<double> unit_weights(const ConePenetrationTest& t, const CptSettings& s) {
  std::vector<double> gamma(t.depth.size(), s.unit_weight.value_or(0));
  if (s.unit_weight) return gamma;
  double last = 0;
  for (std::size_t i = 0; i < gamma.size(); ++i) {
    if (const auto g = correlated_weight(t.f_s[i], t.q_t[i], s)) {
      if (last == 0) std::fill(gamma.begin(), gamma.begin() + long(i), *g);
      last = *g;
    }
    gamma[i] = last;
  }
  if (last == 0) refuse("aucune mesure du frottement latéral : la classification de Robertson ne s'applique pas");
  return gamma;
}

void classify(CptPoint& p) {
  const auto residual = [&](double I_c) { return index_of(normalised(p, exponent_of(I_c, p.sigma_v_eff)), p.F_r) - I_c; };
  double low = 0, high = 1;
  while (residual(high) > 0) high *= 2;
  constexpr int kHalvings = 60;
  for (int i = 0; i < kHalvings; ++i) {
    const double middle = (low + high) / 2;
    (residual(middle) > 0 ? low : high) = middle;
  }
  p.I_c = (low + high) / 2;
  p.n = exponent_of(p.I_c, p.sigma_v_eff);
  p.Q_tn = normalised(p, p.n);
  p.zone = cpt_zone(p.Q_tn, p.F_r);
}

std::vector<CptPoint> points_of(const ConePenetrationTest& t, const CptSettings& s) {
  const std::vector<double> gamma = unit_weights(t, s);
  std::vector<CptPoint> points(t.depth.size());
  double depth = 0, sigma_v = s.gamma_w * std::max(0.0, -s.water_depth);
  for (std::size_t i = 0; i < points.size(); ++i) {
    CptPoint& p = points[i];
    sigma_v += gamma[i] * (t.depth[i] - depth);
    depth = p.depth = t.depth[i];
    p.gamma = gamma[i];
    p.sigma_v = sigma_v;
    p.u_0 = s.gamma_w * std::max(0.0, depth - s.water_depth);
    p.sigma_v_eff = p.sigma_v - p.u_0;
    p.q_n = t.q_t[i] - p.sigma_v;
    const bool stressed = p.sigma_v_eff > 0, loaded = p.q_n > 0;
    p.Q_t = stressed ? p.q_n / p.sigma_v_eff : kNotDefined;
    p.F_r = loaded ? 100 * t.f_s[i] / p.q_n : kNotDefined;
    p.B_q = loaded ? (t.u_2[i] - p.u_0) / p.q_n : kNotDefined;
    p.Q_tn = p.n = p.I_c = kNotDefined;
    if (stressed && loaded && p.F_r > 0) classify(p);
  }
  return points;
}

struct Slice {
  std::size_t point;
  double top, base;
  double thickness() const { return base - top; }
};

std::vector<Slice> slices_of(const std::vector<CptPoint>& points) {
  std::vector<Slice> slices;
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (points[i].zone == 0) continue;
    const double top = slices.empty() ? 0.0 : (points[slices.back().point].depth + points[i].depth) / 2;
    if (!slices.empty()) slices.back().base = top;
    slices.push_back({i, top, points[i].depth});
  }
  if (slices.empty()) refuse("aucune mesure ne peut être classée (frottement, résistance nette ou contrainte effective nuls)");
  return slices;
}

struct Run {
  std::size_t first, last;
  int zone;
  double thickness, index;
  double mean() const { return index / thickness; }
};

Run joined(const Run& a, const Run& b, int zone) { return {a.first, b.last, zone, a.thickness + b.thickness, a.index + b.index}; }

void append(std::vector<Run>& runs, const Run& r) {
  if (!runs.empty() && runs.back().zone == r.zone)
    runs.back() = joined(runs.back(), r, r.zone);
  else
    runs.push_back(r);
}

std::vector<Run> runs_of(const std::vector<Slice>& slices, const std::vector<CptPoint>& points) {
  std::vector<Run> runs;
  for (std::size_t k = 0; k < slices.size(); ++k) {
    const CptPoint& p = points[slices[k].point];
    append(runs, {k, k + 1, p.zone, slices[k].thickness(), slices[k].thickness() * p.I_c});
  }
  return runs;
}

std::size_t nearest_neighbour(const std::vector<Run>& runs, std::size_t i) {
  if (i == 0) return 1;
  if (i + 1 == runs.size()) return i - 1;
  const auto distance = [&](std::size_t j) { return std::abs(runs[j].mean() - runs[i].mean()); };
  return distance(i + 1) < distance(i - 1) ? i + 1 : i - 1;
}

void merge_thin_runs(std::vector<Run>& runs, double min_thickness) {
  while (runs.size() > 1) {
    const auto thinnest = std::min_element(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.thickness < b.thickness; });
    if (thinnest->thickness >= min_thickness) return;
    const std::size_t i = std::size_t(thinnest - runs.begin()), j = nearest_neighbour(runs, i);
    std::vector<Run> next;
    for (std::size_t r = 0; r < runs.size(); ++r) {
      if (r == std::max(i, j)) continue;
      append(next, r == std::min(i, j) ? joined(runs[std::min(i, j)], runs[std::max(i, j)], runs[j].zone) : runs[r]);
    }
    runs = std::move(next);
  }
}

using Correlation = std::function<double(const CptPoint&)>;

std::optional<CptEstimate> estimate(const std::vector<Slice>& slices, const std::vector<CptPoint>& points, const Correlation& value) {
  double thickness = 0, sum = 0, squares = 0;
  for (const Slice& s : slices) {
    const double v = value(points[s.point]);
    if (!std::isfinite(v)) continue;
    thickness += s.thickness(), sum += s.thickness() * v, squares += s.thickness() * v * v;
  }
  if (!(thickness > 0)) return std::nullopt;
  const double mean = sum / thickness;
  return CptEstimate{mean, std::sqrt(std::max(0.0, squares / thickness - mean * mean))};
}

double stiffness_factor(double I_c) { return std::pow(10, 0.55 * I_c + 1.68); }

double constrained_modulus(const CptPoint& p) {
  return p.q_n * (p.I_c > kModulusIndex ? std::min(p.Q_t, kModulusLargest) : 0.0188 * stiffness_factor(p.I_c));
}

double log_permeability(const CptPoint& p) {
  if (!(p.I_c > kPermeabilitySmallest && p.I_c < kPermeabilityLargest)) return kNotDefined;
  return p.I_c <= kPermeabilityIndex ? 0.952 - 3.04 * p.I_c : -4.52 - 1.37 * p.I_c;
}

double small_strain_modulus(const CptPoint& p) { return p.gamma / kGravity * stiffness_factor(p.I_c) * p.q_n / kPa; }
double friction_angle(const CptPoint& p) { return 17.6 + 11 * std::log10(p.Q_tn); }
double relative_density(const CptPoint& p) { return p.I_c < kCleanSandIndex ? std::min(1.0, std::sqrt(p.Q_tn / kDensityConstant)) : kNotDefined; }

double overconsolidation(const CptPoint& p, double k_OCR) {
  return p.Q_t < kOcrLargestResistance ? std::max(1.0, k_OCR * p.Q_t) : kNotDefined;
}

CptLayer layer_of(const Run& run, const std::vector<Slice>& slices, const std::vector<CptPoint>& points, const ConePenetrationTest& t, const CptSettings& s) {
  const std::vector<Slice> all(slices.begin() + long(run.first), slices.begin() + long(run.last));
  CptLayer layer;
  layer.top = all.front().top, layer.base = all.back().base;
  layer.zone = run.zone;
  layer.I_c = run.mean();
  layer.drained = drained_zone(run.zone);
  std::vector<Slice> own;
  double in_zone = 0, resistance = 0, squares = 0;
  for (const Slice& k : all) {
    const CptPoint& p = points[k.point];
    if (p.zone == run.zone) in_zone += k.thickness();
    if (drained_zone(p.zone) == layer.drained) own.push_back(k);
    resistance += k.thickness() * t.q_t[k.point], squares += k.thickness() * t.q_t[k.point] * t.q_t[k.point];
  }
  layer.zone_share = in_zone / run.thickness;
  const double mean = resistance / run.thickness;
  layer.q_t = {mean, std::sqrt(std::max(0.0, squares / run.thickness - mean * mean))};
  const auto of = [&](const Correlation& value) { return estimate(own, points, value); };
  layer.gamma = of([](const CptPoint& p) { return p.gamma; });
  layer.M = of(constrained_modulus);
  layer.G_0 = of(small_strain_modulus);
  layer.k = of(log_permeability);
  if (layer.k) layer.k->mean = std::pow(10, layer.k->mean);
  if (layer.drained) {
    layer.phi = of(friction_angle);
    layer.D_r = of(relative_density);
  } else {
    layer.s_u = of([&](const CptPoint& p) { return p.q_n / s.N_kt; });
    layer.OCR = of([&](const CptPoint& p) { return overconsolidation(p, s.k_OCR); });
    layer.K_0 = of([&](const CptPoint& p) { return 0.5 * std::sqrt(overconsolidation(p, s.k_OCR)); });
  }
  return layer;
}

}

std::string_view cpt_zone_name(int zone) {
  static constexpr std::array<std::string_view, 10> kNames{
      "Non classé",
      "Sols fins sensibles",
      "Sols organiques et argiles",
      "Argiles : argile silteuse à argile",
      "Mélanges silteux : silt argileux à argile silteuse",
      "Mélanges sableux : sable silteux à silt sableux",
      "Sables : sable propre à sable silteux",
      "Sable graveleux à sable dense",
      "Sable très raide à sable argileux",
      "Sols fins très raides"};
  if (zone < 0 || zone >= int(kNames.size())) refuse("zone de 1 à 9 attendue");
  return kNames[std::size_t(zone)];
}

const std::vector<double>& cpt_index_limits() {
  static const std::vector<double> kLimits{1.31, 2.05, 2.60, 2.95, 3.60};
  return kLimits;
}

double cpt_sensitive_limit(double F_r) { return 12 * std::exp(-1.4 * F_r); }

double cpt_stiff_limit(double F_r) {
  const double f = F_r - 0.9, denominator = 0.006 * f - 0.0004 * f * f - 0.002;
  return F_r > kStiffFriction && denominator > 0 ? 1 / denominator : std::numeric_limits<double>::infinity();
}

int cpt_zone(double Q_tn, double F_r) {
  if (!(Q_tn > 0) || !(F_r > 0)) refuse("résistance et frottement normalisés positifs attendus");
  if (Q_tn < cpt_sensitive_limit(F_r)) return 1;
  if (Q_tn >= cpt_stiff_limit(F_r)) return F_r <= kStiffClayFriction ? 8 : 9;
  const auto& limits = cpt_index_limits();
  return 7 - int(std::upper_bound(limits.begin(), limits.end(), index_of(Q_tn, F_r)) - limits.begin());
}

CptInterpretation interpret_cpt(const ConePenetrationTest& test, const CptSettings& settings) {
  check_cone_penetration_test(test);
  check(settings);
  if (!test.has_friction()) refuse("aucune mesure du frottement latéral : la classification de Robertson ne s'applique pas");
  CptInterpretation out;
  out.points = points_of(test, settings);
  const std::vector<Slice> slices = slices_of(out.points);
  std::vector<Run> runs = runs_of(slices, out.points);
  merge_thin_runs(runs, settings.min_thickness);
  for (const Run& r : runs) out.layers.push_back(layer_of(r, slices, out.points, test, settings));
  return out;
}

SoilMaterial cpt_material(const CptLayer& layer, const std::string& name) {
  if (!layer.gamma || !layer.M || !(layer.drained ? layer.phi : layer.s_u)) refuse("la couche n'a pas les valeurs d'un matériau");
  SoilMaterial m;
  m.name = name;
  m.model = SoilMaterial::Model::MohrCoulomb;
  m.gamma_unsat = m.gamma_sat = layer.gamma->mean;
  m.nu = kPoisson;
  m.E = layer.M->mean * (1 + kPoisson) * (1 - 2 * kPoisson) / (1 - kPoisson);
  m.psi = 0;
  if (layer.drained) {
    m.drainage = SoilMaterial::Drainage::Drained;
    m.c = 0;
    m.phi = layer.phi->mean;
  } else {
    m.drainage = SoilMaterial::Drainage::UndrainedB;
    m.c = layer.s_u->mean;
    m.phi = 0;
    if (layer.K_0) m.K0 = layer.K_0->mean;
  }
  if (layer.k) m.k_x = m.k_y = layer.k->mean;
  return m;
}

}
