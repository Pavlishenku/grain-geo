#include "grain/lem/equilibrium.h"

#include <algorithm>
#include <cmath>
#include <functional>

#include "grain/core.h"
#include "grain/errors.h"

namespace grain::lem {

namespace {

constexpr double kMinimumBracket = 1e-3;
constexpr double kFirstFactor = 1.5, kGrowth = 1.5, kLargestFactor = 1e6;
constexpr double kLowestStep = 0.2, kHighestStep = 5;
constexpr double kSecondLambda = 0.1, kLambdaRange = 3, kLambdaStep = 0.1;
constexpr int kSecantIterations = 30;
constexpr double kThrustForceFloor = 1e-3;
constexpr double kGapTolerances = 10;

struct Forces {
  std::vector<double> N, E, X;
  bool admissible = true;
};

struct Sums {
  double resisting = 0, driving = 0;
  bool admissible = true;
};

Forces march(const CanonicalMass& mass, const std::vector<double>& ratio, double F) {
  Forces out;
  const std::size_t n = mass.slices.size();
  out.N.resize(n);
  out.E.assign(n + 1, 0);
  out.X.assign(n + 1, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const CanonicalSlice s = mass.slices[i].at(F);
    const double m = s.T / F, s0 = (s.C - s.U * s.T) / F;
    const double r = i + 1 < n ? ratio[i + 1] : 0;
    const double bracket = s.cos_a + m * s.sin_a + r * (s.sin_a - m * s.cos_a);
    if (!(bracket > kMinimumBracket)) {
      out.admissible = false;
      return out;
    }
    const double N = (s.V + out.X[i] - s0 * s.sin_a - r * (out.E[i] - s0 * s.cos_a + s.H)) / bracket;
    out.N[i] = N;
    out.E[i + 1] = out.E[i] + N * s.sin_a - (s0 + m * N) * s.cos_a + s.H;
    out.X[i + 1] = r * out.E[i + 1];
  }
  return out;
}

double available(const CanonicalSlice& s, double N) { return s.C + (N - s.U) * s.T; }

Sums force_sums(const CanonicalMass& mass, const std::vector<double>& N, double F) {
  Sums out;
  for (std::size_t i = 0; i < N.size(); ++i) {
    const CanonicalSlice s = mass.slices[i].at(F);
    out.resisting += available(s, N[i]) * s.cos_a;
    out.driving += N[i] * s.sin_a + s.H;
  }
  return out;
}

Sums moment_sums(const CanonicalMass& mass, const std::vector<double>& N, double F) {
  Sums out;
  for (std::size_t i = 0; i < N.size(); ++i) {
    const CanonicalSlice s = mass.slices[i].at(F);
    const double rx = s.middle.x - mass.axis.x, ry = s.middle.y - mass.axis.y;
    out.resisting += available(s, N[i]) * (-rx * s.sin_a - ry * s.cos_a);
    out.driving += N[i] * (rx * s.cos_a - ry * s.sin_a) - rx * s.V - ry * s.H + s.M;
  }
  return out;
}

struct FactorSolution {
  std::optional<double> F;
  bool drives = true;
  int iterations = 0;
};

FactorSolution fixed_point(const std::function<Sums(double)>& sums, double start, const AnalysisOptions& options) {
  FactorSolution out;
  double F = start, F_previous = 0, r_previous = 0, too_small = 0;
  bool has_previous = false;
  for (out.iterations = 1; out.iterations <= options.max_iterations; ++out.iterations) {
    const Sums s = sums(F);
    out.drives = !s.admissible || s.driving > 0;
    if (!s.admissible || !out.drives) {
      too_small = std::max(too_small, F);
      F *= kGrowth;
      has_previous = false;
      if (F > kLargestFactor) return out;
      continue;
    }
    if (!(s.resisting > 0)) return out;
    const double next = s.resisting / s.driving, r = next - F;
    if (std::fabs(r) <= options.tolerance * F) {
      out.F = next;
      return out;
    }
    double step = next;
    if (has_previous && r != r_previous) step = F - r * (F - F_previous) / (r - r_previous);
    if (!(step > kLowestStep * F && step < kHighestStep * F)) step = std::clamp(next, kLowestStep * F, kHighestStep * F);
    if (step <= too_small) step = (too_small + F) / 2;
    F_previous = F;
    r_previous = r;
    has_previous = true;
    F = step;
  }
  return out;
}

double tan_deg(double angle) { return std::tan(angle * kPi / 180); }
double angle_deg(double sin_a, double cos_a) { return std::atan2(sin_a, cos_a) * 180 / kPi; }

double interslice_value(const IntersliceFunction& f, double s) {
  switch (f.kind) {
    case IntersliceFunction::Kind::Constant: return 1;
    case IntersliceFunction::Kind::HalfSine: return std::sin(kPi * s);
    case IntersliceFunction::Kind::Trapezoid: return f.start + (f.end - f.start) * s;
    case IntersliceFunction::Kind::Table: break;
  }
  if (s <= f.s.front()) return f.f.front();
  for (std::size_t i = 1; i < f.s.size(); ++i)
    if (s <= f.s[i]) return f.f[i - 1] + (f.f[i] - f.f[i - 1]) * (s - f.s[i - 1]) / (f.s[i] - f.s[i - 1]);
  return f.f.back();
}

double at_interface(const CanonicalMass& mass, const std::vector<double>& v, std::size_t i) {
  const double uphill = mass.slices[i - 1].width, downhill = mass.slices[i].width;
  return (v[i - 1] * downhill + v[i] * uphill) / (uphill + downhill);
}

class Solver {
 public:
  Solver(const CanonicalMass& mass, const AnalysisOptions& options) : mass_(mass), options_(options) {
    ratio_.assign(mass.interfaces.size(), 0);
  }

  EquilibriumState solve() {
    require_strength();
    switch (options_.method) {
      case Method::Fellenius: return fellenius();
      case Method::BishopSimplified: return single(true);
      case Method::JanbuSimplified: return single(false);
      case Method::JanbuCorrected: return janbu_corrected();
      case Method::JanbuGeneralised: return janbu_generalised();
      case Method::Spencer:
      case Method::MorgensternPrice: return both_equilibria();
      case Method::CorpsOfEngineers1:
      case Method::CorpsOfEngineers2:
      case Method::LoweKarafiath:
        for (std::size_t i = 1; i + 1 < ratio_.size(); ++i) ratio_[i] = tan_deg(prescribed_inclination(i));
        return single(false);
      case Method::Sarma: break;
    }
    fail("équilibre limite : méthode non résolue par tranches verticales");
  }

  std::vector<LambdaPoint> curve(const std::vector<double>& lambdas) {
    require_strength();
    set_shape();
    std::vector<LambdaPoint> out;
    for (const double l : lambdas) out.push_back(at_lambda(l, kFirstFactor));
    return out;
  }

 private:
  void require_strength() const {
    const bool some = std::any_of(mass_.slices.begin(), mass_.slices.end(),
                                  [](const CanonicalSlice& s) { return s.C > 0 || s.T > 0; });
    require(some, "équilibre limite : résistance nulle sur toute la surface de glissement");
  }

  FactorSolution factor(bool moment, double start) const {
    return fixed_point(
        [&](double F) {
          const Forces f = march(mass_, ratio_, F);
          if (!f.admissible) return Sums{0, 0, false};
          return moment ? moment_sums(mass_, f.N, F) : force_sums(mass_, f.N, F);
        },
        start, options_);
  }

  double solved(const FactorSolution& s) const {
    require(s.drives, "équilibre limite : les charges n'entraînent pas la masse dans le sens de glissement");
    require_converged(s.F.has_value(), "équilibre limite : le coefficient de sécurité ne converge pas", s.iterations);
    return *s.F;
  }

  void store(EquilibriumState& out, double F, const Forces& f) const {
    out.factor = F;
    out.N = f.N;
    out.E = f.E;
    out.X = f.X;
    out.S.resize(f.N.size());
    for (std::size_t i = 0; i < f.N.size(); ++i) out.S[i] = available(mass_.slices[i], f.N[i]) / F;
    out.thrust.assign(f.E.size(), kNotComputed);
  }

  EquilibriumState single(bool moment) const {
    EquilibriumState out;
    const FactorSolution s = factor(moment, kFirstFactor);
    const double F = solved(s);
    out.iterations = s.iterations;
    (moment ? out.F_moment : out.F_force) = F;
    store(out, F, march(mass_, ratio_, F));
    return out;
  }

  EquilibriumState fellenius() const {
    const auto forces = [this](double F) {
      Forces f;
      f.E.assign(mass_.interfaces.size(), 0);
      f.X.assign(mass_.interfaces.size(), 0);
      for (const CanonicalSlice& slice : mass_.slices) {
        const CanonicalSlice s = slice.at(F);
        f.N.push_back(s.V * s.cos_a - s.H * s.sin_a);
      }
      return f;
    };
    const FactorSolution s =
        fixed_point([&](double F) { return moment_sums(mass_, forces(F).N, F); }, kFirstFactor, options_);
    EquilibriumState out;
    out.F_moment = solved(s);
    out.iterations = s.iterations;
    store(out, out.F_moment, forces(out.F_moment));
    return out;
  }

  EquilibriumState janbu_corrected() const {
    EquilibriumState out = single(false);
    const CanonicalInterface &a = mass_.interfaces.front(), &b = mass_.interfaces.back();
    const double L = std::hypot(b.x - a.x, b.base - a.base);
    double d = 0;
    for (const CanonicalInterface& p : mass_.interfaces)
      d = std::max(d, std::fabs((b.x - a.x) * (p.base - a.base) - (b.base - a.base) * (p.x - a.x)) / L);
    const auto every = [this](const auto& test) {
      return std::all_of(mass_.slices.begin(), mass_.slices.end(), test);
    };
    double b1 = 0.50;
    if (every([](const CanonicalSlice& s) { return s.T == 0; })) b1 = 0.69;
    else if (every([](const CanonicalSlice& s) { return s.C == 0; })) b1 = 0.31;
    const double ratio = d / L;
    out.janbu_f0 = 1 + b1 * (ratio - 1.4 * ratio * ratio);
    out.factor = out.janbu_f0 * out.F_force;
    return out;
  }

  double prescribed_inclination(std::size_t i) const {
    if (options_.method == Method::CorpsOfEngineers1) {
      const CanonicalInterface &a = mass_.interfaces.front(), &b = mass_.interfaces.back();
      return angle_deg(a.base - b.base, b.x - a.x);
    }
    const auto mean = [&](const auto& angle) { return (angle(i - 1) + angle(i)) / 2; };
    const double ground = mean([&](std::size_t k) { return mass_.slices[k].ground_angle; });
    if (options_.method == Method::CorpsOfEngineers2) return ground;
    const double base = mean([&](std::size_t k) { return angle_deg(mass_.slices[k].sin_a, mass_.slices[k].cos_a); });
    return (ground + base) / 2;
  }

  EquilibriumState janbu_generalised() const {
    const std::size_t n = mass_.slices.size();
    const auto size = static_cast<Eigen::Index>(n + 1);
    EquilibriumState out;
    std::vector<double> thrust(n + 1), slope(n);
    for (std::size_t i = 0; i <= n; ++i) {
      const CanonicalInterface& f = mass_.interfaces[i];
      thrust[i] = f.base + options_.thrust_ratio * (f.top - f.base);
    }
    for (std::size_t i = 0; i < n; ++i) slope[i] = (thrust[i] - thrust[i + 1]) / mass_.slices[i].width;
    MatX shear = MatX::Zero(size, size);
    for (std::size_t i = 1; i < n; ++i) {
      const auto k = static_cast<Eigen::Index>(i);
      const double uphill = mass_.slices[i - 1].width, downhill = mass_.slices[i].width, both = uphill + downhill;
      const double h = thrust[i] - mass_.interfaces[i].base;
      const double before = h * downhill / (both * uphill), after = h * uphill / (both * downhill);
      shear(k, k - 1) = before;
      shear(k, k) = at_interface(mass_, slope, i) - before + after;
      shear(k, k + 1) = -after;
    }
    const auto forces = [&](double F) { return thrust_line_forces(shear, F); };
    const FactorSolution s = fixed_point(
        [&](double F) {
          const Forces f = forces(F);
          return f.admissible ? force_sums(mass_, f.N, F) : Sums{0, 0, false};
        },
        kFirstFactor, options_);
    out.F_force = solved(s);
    out.iterations = s.iterations;
    store(out, out.F_force, forces(out.F_force));
    out.thrust = thrust;
    return out;
  }

  Forces thrust_line_forces(const MatX& shear, double F) const {
    const std::size_t n = mass_.slices.size();
    const auto size = static_cast<Eigen::Index>(n);
    std::vector<double> moment(n);
    for (std::size_t i = 0; i < n; ++i) moment[i] = mass_.slices[i].at(F).M / mass_.slices[i].width;
    VecX lever = VecX::Zero(size + 1);
    for (std::size_t i = 1; i < n; ++i) lever(static_cast<Eigen::Index>(i)) = at_interface(mass_, moment, i);
    Forces out;
    MatX A = MatX::Zero(size, size + 1);
    VecX b(size), p(size);
    for (Eigen::Index i = 0; i < size; ++i) {
      const CanonicalSlice s = mass_.slices[static_cast<std::size_t>(i)].at(F);
      const double m = s.T / F, s0 = (s.C - s.U * s.T) / F;
      p(i) = s.cos_a + m * s.sin_a;
      if (!(p(i) > kMinimumBracket)) {
        out.admissible = false;
        return out;
      }
      const double t = (s.sin_a - m * s.cos_a) / p(i);
      A(i, i + 1) = 1;
      A(i, i) = -1;
      A.row(i) -= t * (shear.row(i) - shear.row(i + 1));
      b(i) = t * (s.V - s0 * s.sin_a - lever(i) + lever(i + 1)) - s0 * s.cos_a + s.H;
    }
    VecX E = VecX::Zero(size + 1);
    E.tail(size) = A.rightCols(size).partialPivLu().solve(b);
    const VecX X = shear * E - lever;
    out.E.assign(E.data(), E.data() + E.size());
    out.X.assign(X.data(), X.data() + X.size());
    for (Eigen::Index i = 0; i < size; ++i) {
      const CanonicalSlice s = mass_.slices[static_cast<std::size_t>(i)].at(F);
      out.N.push_back((s.V + X(i) - X(i + 1) - (s.C - s.U * s.T) / F * s.sin_a) / p(i));
    }
    return out;
  }

  LambdaPoint at_lambda(double lambda, double start) {
    for (std::size_t i = 0; i < shape_.size(); ++i) ratio_[i] = lambda * shape_[i];
    LambdaPoint out;
    out.lambda = lambda;
    const FactorSolution m = factor(true, start), f = factor(false, start);
    iterations_ += m.iterations + f.iterations;
    drives_ = m.drives && f.drives;
    out.F_moment = m.F.value_or(kNotComputed);
    out.F_force = f.F.value_or(kNotComputed);
    return out;
  }

  void set_shape() {
    IntersliceFunction function = options_.interslice;
    if (options_.method == Method::Spencer) function.kind = IntersliceFunction::Kind::Constant;
    const double x0 = mass_.interfaces.front().x, L = mass_.interfaces.back().x - x0;
    for (const CanonicalInterface& i : mass_.interfaces) shape_.push_back(interslice_value(function, (i.x - x0) / L));
  }

  EquilibriumState both_equilibria() {
    set_shape();
    const LambdaPoint origin = at_lambda(0, kFirstFactor);
    require(drives_, "équilibre limite : les charges n'entraînent pas la masse dans le sens de glissement");
    std::optional<LambdaPoint> root = secant(origin);
    if (!root) root = scan();
    require_converged(root.has_value(),
                      "équilibre limite : aucun lambda ne satisfait les équilibres des moments et des forces",
                      iterations_);
    EquilibriumState out;
    at_lambda(root->lambda, root->F_force);
    store(out, root->F_force, march(mass_, ratio_, root->F_force));
    out.lambda = root->lambda;
    out.F_moment = root->F_moment;
    out.F_force = root->F_force;
    out.thrust = thrust_line(out);
    out.iterations = iterations_;
    return out;
  }

  static double gap(const LambdaPoint& p) { return p.F_moment - p.F_force; }
  bool closed(const LambdaPoint& p) const {
    return std::fabs(gap(p)) <= kGapTolerances * options_.tolerance * p.F_force;
  }

  std::optional<LambdaPoint> secant(LambdaPoint a) {
    if (!std::isfinite(gap(a))) return std::nullopt;
    if (closed(a)) return a;
    LambdaPoint b = at_lambda(kSecondLambda, a.F_force);
    for (int k = 0; k < kSecantIterations && std::isfinite(gap(b)); ++k) {
      if (closed(b)) return b;
      if (gap(b) == gap(a)) return std::nullopt;
      const double next = b.lambda - gap(b) * (b.lambda - a.lambda) / (gap(b) - gap(a));
      if (!(std::fabs(next) <= kLambdaRange)) return std::nullopt;
      a = b;
      b = at_lambda(next, b.F_force);
    }
    return std::nullopt;
  }

  std::optional<LambdaPoint> scan() {
    const int n = static_cast<int>(std::lround(kLambdaRange / kLambdaStep));
    for (int k = 0; k < n; ++k)
      for (const double sign : {1.0, -1.0}) {
        LambdaPoint a = at_lambda(sign * k * kLambdaStep, kFirstFactor);
        LambdaPoint b = at_lambda(sign * (k + 1) * kLambdaStep, kFirstFactor);
        if (!(gap(a) * gap(b) <= 0)) continue;
        for (int j = 0; j < options_.max_iterations; ++j) {
          if (closed(a)) return a;
          if (closed(b)) return b;
          const LambdaPoint c = at_lambda((a.lambda + b.lambda) / 2, kFirstFactor);
          if (!std::isfinite(gap(c))) break;
          (gap(a) * gap(c) <= 0 ? b : a) = c;
        }
      }
    return std::nullopt;
  }

  std::vector<double> thrust_line(const EquilibriumState& s) const {
    double largest = 0;
    for (const double e : s.E) largest = std::max(largest, std::fabs(e));
    const double floor = kThrustForceFloor * largest;
    std::vector<double> out(s.E.size(), kNotComputed);
    double moment = 0;
    for (std::size_t i = 0; i < mass_.slices.size(); ++i) {
      const CanonicalSlice c = mass_.slices[i].at(s.factor);
      moment += c.middle.y * (s.E[i + 1] - s.E[i]) - c.width / 2 * (s.X[i] + s.X[i + 1]) - c.M;
      if (i + 1 < mass_.slices.size() && std::fabs(s.E[i + 1]) > floor) out[i + 1] = moment / s.E[i + 1];
    }
    return out;
  }

  const CanonicalMass& mass_;
  const AnalysisOptions& options_;
  std::vector<double> ratio_;
  std::vector<double> shape_;
  int iterations_ = 0;
  bool drives_ = true;
};

}

Direction sliding_direction(const SlicedMass& mass, Direction asked) {
  if (asked != Direction::Automatic) return asked;
  double along = 0;
  for (const Slice& s : mass.slices) {
    const double dx = s.base_right.x - s.base_left.x, dy = s.base_right.y - s.base_left.y;
    double fx = 0, fy = -s.soil.weight;
    for (const Load& l : s.loads) fx += l.fx, fy += l.fy;
    along += (fx * dx + fy * dy) / std::hypot(dx, dy);
  }
  return along >= 0 ? Direction::Right : Direction::Left;
}

CanonicalMass canonical_mass(const SlicedMass& mass, const std::vector<BaseStrength>& strength, Direction direction,
                             const Point2& earthquake, const std::optional<Point2>& axis) {
  const double sign = direction == Direction::Right ? 1 : -1;
  const std::size_t n = mass.slices.size();
  CanonicalMass out;
  double top = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t i = sign > 0 ? k : n - 1 - k;
    const Slice& s = mass.slices[i];
    const Point2& uphill = sign > 0 ? s.base_left : s.base_right;
    const Point2& downhill = sign > 0 ? s.base_right : s.base_left;
    const double top_up = sign > 0 ? s.top_left : s.top_right, top_down = sign > 0 ? s.top_right : s.top_left;
    CanonicalSlice c;
    c.width = sign * (downhill.x - uphill.x);
    c.length = std::hypot(c.width, downhill.y - uphill.y);
    c.cos_a = c.width / c.length;
    c.sin_a = (uphill.y - downhill.y) / c.length;
    c.ground_angle = angle_deg(top_up - top_down, c.width);
    c.middle = {sign * s.middle().x, s.middle().y};
    const auto apply = [&](double fx, double fy, const Point2& at) {
      c.H += sign * fx;
      c.V -= fy;
      c.M += (sign * at.x - c.middle.x) * fy - (at.y - c.middle.y) * sign * fx;
    };
    for (const Load& l : s.mobilised) apply(l.fx, l.fy, l.at);
    std::swap(c.V, c.Vp), std::swap(c.H, c.Hp), std::swap(c.M, c.Mp);
    apply(sign * earthquake.x * s.soil.weight, (earthquake.y - 1) * s.soil.weight, s.soil.centroid);
    for (const Load& l : s.loads) apply(l.fx, l.fy, l.at);
    c.C = strength[i].c * c.length;
    c.U = strength[i].u * c.length;
    c.T = strength[i].tan_phi;
    if (k == 0) out.interfaces.push_back({sign * uphill.x, uphill.y, top_up});
    out.interfaces.push_back({sign * downhill.x, downhill.y, top_down});
    top = std::max({top, top_up, top_down});
    out.slices.push_back(c);
  }
  const double x0 = out.interfaces.front().x, x1 = out.interfaces.back().x;
  out.axis = axis ? Point2{sign * axis->x, axis->y} : Point2{(x0 + x1) / 2, top + (x1 - x0)};
  return out;
}

CanonicalSlice CanonicalSlice::at(double F) const {
  CanonicalSlice s = *this;
  s.V += Vp / F, s.H += Hp / F, s.M += Mp / F;
  s.Vp = s.Hp = s.Mp = 0;
  return s;
}

EquilibriumState solve_equilibrium(const CanonicalMass& mass, const AnalysisOptions& options) {
  return Solver(mass, options).solve();
}

std::vector<LambdaPoint> solve_lambda_curve(const CanonicalMass& mass, const AnalysisOptions& options,
                                            const std::vector<double>& lambdas) {
  return Solver(mass, options).curve(lambdas);
}

}
