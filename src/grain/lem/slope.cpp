#include "grain/lem/slope.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"
#include "grain/errors.h"
#include "grain/lem/analysis.h"
#include "grain/lem/loads.h"
#include "grain/lem/sarma.h"

namespace grain::lem {

namespace {

constexpr int kFewestSlices = 3;
constexpr double kNegativeForce = 1e-9;
constexpr double kEnvelopeTolerance = 1e-8;
constexpr int kLinearisations = 200, kRelaxedFrom = 10;

void check(bool ok, const std::string& msg) { require(ok, "équilibre limite : " + msg); }

double degrees(double rad) { return rad * 180 / kPi; }

std::optional<Point2> moment_axis(const SlipSurface& surface) {
  return surface.kind == SlipSurface::Kind::Circle ? surface.centre : surface.moment_axis;
}

double weight_stress(const Slice& s) {
  return s.soil.weight / (s.base_right.x - s.base_left.x) - std::max(s.u, 0.0);
}

void describe(const SlicedMass& mass, const std::vector<BaseStrength>& strength, SlopeResult& out) {
  const double sign = out.direction == Direction::Right ? 1 : -1;
  for (std::size_t i = 0; i < mass.slices.size(); ++i) {
    const Slice& s = mass.slices[i];
    SliceResult r;
    r.x_left = s.base_left.x, r.x_right = s.base_right.x;
    r.base_left = s.base_left.y, r.base_right = s.base_right.y;
    r.top_left = s.top_left, r.top_right = s.top_right;
    const double dx = r.x_right - r.x_left, dy = r.base_right - r.base_left;
    r.alpha = degrees(std::atan2(-sign * dy, dx));
    r.length = std::hypot(dx, dy);
    r.material = s.material;
    r.weight = s.soil.weight;
    r.u = strength[i].u;
    r.c = strength[i].c;
    r.phi = degrees(std::atan(strength[i].tan_phi));
    out.weight += r.weight;
    out.slices.push_back(r);
    out.surface.push_back(s.base_left);
    InterfaceResult f;
    f.x = s.base_left.x, f.base = s.base_left.y, f.top = s.top_left;
    out.interfaces.push_back(f);
    out.depth = std::max({out.depth, s.top_left - s.base_left.y, s.top_right - s.base_right.y});
  }
  const Slice& last = mass.slices.back();
  out.surface.push_back(last.base_right);
  InterfaceResult f;
  f.x = last.base_right.x, f.base = last.base_right.y, f.top = last.top_right;
  out.interfaces.push_back(f);
}

void store_forces(const std::vector<double>& N, const std::vector<double>& S, const std::vector<double>& E,
                  const std::vector<double>& X, SlopeResult& out) {
  const std::size_t n = out.slices.size();
  const bool right = out.direction == Direction::Right;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t k = right ? i : n - 1 - i;
    out.slices[i].N = N[k];
    out.slices[i].S = S[k];
  }
  for (std::size_t i = 0; i <= n; ++i) {
    const std::size_t k = right ? i : n - i;
    out.interfaces[i].E = E[k];
    out.interfaces[i].X = X[k];
  }
}

void add_warning(SlopeWarning::Kind kind, std::vector<int> where, const char* message, SlopeResult& out) {
  if (!where.empty()) out.warnings.push_back({kind, std::move(where), message});
}

void check_forces(SlopeResult& out) {
  double scale = 0;
  for (const SliceResult& s : out.slices) scale = std::max(scale, std::fabs(s.N));
  std::vector<int> normal, interslice, thrust;
  for (std::size_t i = 0; i < out.slices.size(); ++i) {
    const SliceResult& s = out.slices[i];
    const double effective = s.phi > 0 ? s.N - s.u * s.length : s.N;
    if (effective < -kNegativeForce * scale) normal.push_back(static_cast<int>(i));
  }
  const double close = 1e-6 * out.depth;
  for (std::size_t i = 1; i + 1 < out.interfaces.size(); ++i) {
    const InterfaceResult& f = out.interfaces[i];
    if (f.E < -kNegativeForce * scale) interslice.push_back(static_cast<int>(i));
    if (f.thrust < f.base - close || f.thrust > f.top + close) thrust.push_back(static_cast<int>(i));
  }
  add_warning(SlopeWarning::Kind::NegativeNormal, std::move(normal),
              "effort normal négatif à la base de tranches (traction que le sol ne porte pas)", out);
  add_warning(SlopeWarning::Kind::NegativeInterslice, std::move(interslice),
              "traction entre tranches : envisager une fissure de traction", out);
  add_warning(SlopeWarning::Kind::ThrustOutside, std::move(thrust), "ligne de poussée hors de la masse glissante", out);
}

}

SlipSurface circle(const Point2& centre, double radius) {
  SlipSurface s;
  s.kind = SlipSurface::Kind::Circle;
  s.centre = centre;
  s.radius = radius;
  return s;
}

SlipSurface polyline(std::vector<Point2> points) {
  SlipSurface s;
  s.kind = SlipSurface::Kind::Polyline;
  s.points = std::move(points);
  return s;
}

void check_options(const AnalysisOptions& o) {
  check(o.slices >= kFewestSlices, "au moins trois tranches attendues");
  check(o.tolerance > 0 && o.tolerance < 1e-2, "tolérance dans ]0, 0,01[ attendue");
  check(o.max_iterations >= 1, "nombre d'itérations positif attendu");
  check(o.thrust_ratio > 0 && o.thrust_ratio < 1, "ligne de poussée : rapport de hauteur dans ]0, 1[ attendu");
  const IntersliceFunction& f = o.interslice;
  if (f.kind == IntersliceFunction::Kind::Table) {
    check(f.s.size() == f.f.size() && !f.s.empty(), "table de f(x) : autant d'abscisses que de valeurs attendues");
    for (std::size_t i = 0; i < f.s.size(); ++i)
      check(std::isfinite(f.f[i]) && f.s[i] >= 0 && f.s[i] <= 1 && (i == 0 || f.s[i] > f.s[i - 1]),
            "table de f(x) : abscisses croissantes dans [0, 1] et valeurs finies attendues");
  }
  if (f.kind == IntersliceFunction::Kind::Trapezoid)
    check(std::isfinite(f.start) && std::isfinite(f.end), "f(x) en trapèze : valeurs finies attendues");
}

SlidingMass sliding_mass(const PreparedSlope& slope, const SlipSurface& surface, const AnalysisOptions& options,
                         const std::vector<double>& abscissae) {
  check(surface.side_angles.empty() || options.method == Method::Sarma,
        "les faces inclinées sont réservées à la méthode de Sarma");
  const bool crack = slope.model.tension_crack.has_value();
  SlidingMass out;
  if (surface.side_angles.empty()) {
    Cut cut{options.slices, std::nullopt, abscissae};
    out.sliced = slice_mass(slope, surface, cut);
    out.direction = sliding_direction(out.sliced, options.direction);
    if (crack) {
      cut.cracked = out.direction;
      out.sliced = slice_mass(slope, surface, cut);
    }
  } else {
    check(!crack, "blocs de Sarma à faces inclinées : la fissure de traction n'est pas prise en compte");
    out.sliced = inclined_blocks(slope, surface);
    out.direction = sliding_direction(out.sliced, options.direction);
  }
  out.reinforcements = add_reinforcements(slope, out.direction, out.sliced);
  return out;
}

std::vector<BaseStrength> base_strengths(const PreparedSlope& slope, const SlicedMass& mass,
                                         const std::vector<double>& effective_stress) {
  std::vector<BaseStrength> out;
  for (std::size_t i = 0; i < mass.slices.size(); ++i) {
    const Slice& s = mass.slices[i];
    const double angle = degrees(std::atan2(s.base_right.y - s.base_left.y, s.base_right.x - s.base_left.x));
    const double stress = effective_stress.empty() ? weight_stress(s) : effective_stress[i];
    out.push_back(base_strength(slope.model.materials[static_cast<std::size_t>(s.material)],
                                {s.middle(), s.u, angle, stress}, slope.model.gamma_w));
  }
  return out;
}

SlopeResult analyse_mass(const PreparedSlope& slope, const SlipSurface& surface, const SlidingMass& mass,
                         const std::vector<BaseStrength>& strength, const AnalysisOptions& options) {
  const std::optional<Point2> axis = moment_axis(surface);
  const bool sarma = options.method == Method::Sarma;
  check(axis || (options.method != Method::Fellenius && options.method != Method::BishopSimplified),
        "Fellenius et Bishop équilibrent les seuls moments : sur une polyligne, donner l'axe des moments");
  SlopeResult out;
  out.method = options.method;
  out.direction = mass.direction;
  out.reinforcements = mass.reinforcements;
  describe(mass.sliced, strength, out);
  if (sarma) {
    const SarmaMass blocks = sarma_mass(slope, mass.sliced, strength, out.direction, surface.side_angles);
    const SarmaState state = solve_sarma(blocks, slope.model.k_h, options);
    out.factor = out.F_force = state.factor;
    out.critical_acceleration = state.critical_acceleration;
    out.iterations = state.iterations;
    store_forces(state.N, state.S, state.E, state.X, out);
    for (std::size_t i = 0; i < surface.side_angles.size(); ++i) out.interfaces[i].side_angle = surface.side_angles[i];
  } else {
    const CanonicalMass canonical =
        canonical_mass(mass.sliced, strength, out.direction, {slope.model.k_h, slope.model.k_v}, axis);
    const EquilibriumState state = solve_equilibrium(canonical, options);
    out.factor = state.factor;
    out.F_moment = state.F_moment;
    out.F_force = state.F_force;
    out.lambda = state.lambda;
    out.janbu_f0 = state.janbu_f0;
    out.iterations = state.iterations;
    store_forces(state.N, state.S, state.E, state.X, out);
    const std::size_t n = out.interfaces.size();
    for (std::size_t i = 0; i < n; ++i)
      out.interfaces[i].thrust = state.thrust[out.direction == Direction::Right ? i : n - 1 - i];
  }
  check_forces(out);
  return out;
}

SlopeResult analyse_prepared(const PreparedSlope& slope, const SlipSurface& surface, const AnalysisOptions& options) {
  return analyse_sliding(slope, surface, sliding_mass(slope, surface, options), options);
}

SlopeResult analyse_sliding(const PreparedSlope& slope, const SlipSurface& surface, const SlidingMass& mass,
                            const AnalysisOptions& options) {
  const std::vector<Slice>& slices = mass.sliced.slices;
  const auto material = [&](std::size_t i) -> const SlopeMaterial& {
    return slope.model.materials[static_cast<std::size_t>(slices[i].material)];
  };
  bool linear = true;
  for (std::size_t i = 0; i < slices.size(); ++i) linear = linear && !nonlinear(material(i));
  SlopeResult out = analyse_mass(slope, surface, mass, base_strengths(slope, mass.sliced), options);
  if (linear) return out;

  std::vector<double> at(slices.size(), 0);
  int iterations = out.iterations;
  for (int k = 0; k < kLinearisations; ++k) {
    double gap = 0, largest = 0;
    for (std::size_t i = 0; i < slices.size(); ++i) {
      const SliceResult& s = out.slices[i];
      const double stress = s.N / s.length - s.u;
      at[i] = k >= kRelaxedFrom ? (at[i] + stress) / 2 : stress;
      if (!nonlinear(material(i))) continue;
      const double tau = envelope_at(material(i), stress).tau;
      largest = std::max(largest, std::fabs(tau));
      gap = std::max(gap, std::fabs(s.c + stress * std::tan(s.phi * kPi / 180) - tau));
    }
    if (gap <= kEnvelopeTolerance * largest) {
      out.iterations = iterations;
      return out;
    }
    out = analyse_mass(slope, surface, mass, base_strengths(slope, mass.sliced, at), options);
    iterations += out.iterations;
  }
  fail_convergence("équilibre limite : la linéarisation de l'enveloppe de résistance ne converge pas", iterations);
}

SlopeResult analyse(const SlopeModel& model, const SlipSurface& surface, const AnalysisOptions& options) {
  check_options(options);
  return analyse_prepared(PreparedSlope(model), surface, options);
}

std::vector<LambdaPoint> lambda_curve(const SlopeModel& model, const SlipSurface& surface,
                                      const AnalysisOptions& options, const std::vector<double>& lambdas) {
  check_options(options);
  check(options.method == Method::Spencer || options.method == Method::MorgensternPrice,
        "courbes F(lambda) : méthode de Spencer ou de Morgenstern-Price attendue");
  const PreparedSlope slope(model);
  const SlidingMass mass = sliding_mass(slope, surface, options);
  const CanonicalMass canonical = canonical_mass(mass.sliced, base_strengths(slope, mass.sliced), mass.direction,
                                                 {slope.model.k_h, slope.model.k_v}, moment_axis(surface));
  return solve_lambda_curve(canonical, options, lambdas);
}

}
