#include "grain/geo/monopile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <Eigen/SparseLU>
#include <Eigen/SparseCore>

#include "grain/errors.h"
#include "grain/geo/monopile_beam.h"

namespace grain::geo {

namespace {

constexpr int kMostElements = 1000;
constexpr int kNewtonIterations = 40;
constexpr double kNewtonTolerance = 1e-8;
constexpr double kSmallestStep = 1.0 / 4096;
constexpr double kLeastSlenderness = 2, kLargestSlenderness = 6, kLeastEccentricity = 5, kLargestEccentricity = 15;

void need(bool ok, const std::string& message) {
  if (!ok) throw Error("monopieu : " + message);
}
std::string quoted(const std::string& name) { return "« " + name + " »"; }

bool uses_undrained_strength(const MonopileCurves& c) {
  if (const auto* pisa = std::get_if<PisaCurves>(&c)) return pisa->by == PisaCurves::Normalisation::UndrainedStrength;
  return std::holds_alternative<MatlockCurves>(c);
}
bool is_pisa(const MonopileCurves& c) { return std::holds_alternative<PisaCurves>(c); }

void validate_profile(const DepthProfile& p, const std::string& what, const std::string& layer) {
  need(!p.points.empty(), "le profil de " + what + " de la couche " + quoted(layer) + " est à donner");
  for (std::size_t i = 0; i < p.points.size(); ++i) {
    need(p.points[i].second >= 0 && std::isfinite(p.points[i].second),
         "le profil de " + what + " de la couche " + quoted(layer) + " a une valeur négative");
    need(i == 0 || p.points[i].first > p.points[i - 1].first,
         "les profondeurs du profil de " + what + " de la couche " + quoted(layer) + " doivent croître");
  }
}

using Term = Eigen::Triplet<double>;

class Assembly {
 public:
  explicit Assembly(const MonopileModel& m) : m_(m), pile_{m.pile.D, m.pile.L} {
    std::vector<double> stops{-m.pile.h, 0, m.pile.L};
    for (const auto& w : m.pile.wall)
      if (w.top > -m.pile.h && w.top < m.pile.L) stops.push_back(w.top);
    for (const auto& l : m.layers)
      if (l.top > 0 && l.top < m.pile.L) stops.push_back(l.top);
    std::sort(stops.begin(), stops.end());
    line_ = beam_line(stops, m.pile.L / m.elements);
    ground_ = int(std::find(line_.z.begin(), line_.z.end(), 0.0) - line_.z.begin());
    for (int e = 0; e < line_.elements(); ++e) elements_.push_back(element(e));
    base_soil_ = monopile_soil(m, monopile_base(m));
    base_curves_ = &m.layers[std::size_t(monopile_layer(m, monopile_base(m)))].curves;
  }

  int unknowns() const { return line_.unknowns(); }
  int ground() const { return 2 * ground_; }
  int head() const { return 0; }
  int shears() const { return 2 * int(line_.z.size()); }

  void internal(const VecX& U, VecX& F, std::vector<Term>& K) const {
    F.setZero(unknowns()), K.clear();
    for (int e = 0; e < line_.elements(); ++e) {
      const auto dofs = line_.of(e);
      const Element& el = elements_[std::size_t(e)];
      BeamVector u;
      for (int i = 0; i < 5; ++i) u[i] = U[dofs[std::size_t(i)]];
      BeamVector f = el.stiffness * u;
      BeamMatrix k = el.stiffness;
      for (const SoilGauss& g : el.soil) {
        const ShaftReaction r = shaft_reaction(*g.curves, g.point, pile_, g.shapes.v.dot(u), g.shapes.psi.dot(u));
        f += g.w * (r.p * g.shapes.v + r.m * g.shapes.psi);
        k += g.w * (r.dp_dv * g.shapes.v * g.shapes.v.transpose() + r.dm_dpsi * g.shapes.psi * g.shapes.psi.transpose() +
                    r.dm_dv * g.shapes.psi * g.shapes.v.transpose());
      }
      for (int i = 0; i < 5; ++i) {
        F[dofs[std::size_t(i)]] += f[i];
        for (int j = 0; j < 5; ++j) K.emplace_back(dofs[std::size_t(i)], dofs[std::size_t(j)], k(i, j));
      }
    }
    const int b = 2 * line_.elements();
    const BaseReaction r = base(U);
    F[b] += r.H.value, K.emplace_back(b, b, r.H.slope);
    F[b + 1] += r.M.value, K.emplace_back(b + 1, b + 1, r.M.slope);
  }

  BaseReaction base(const VecX& U) const {
    const int b = 2 * line_.elements();
    return base_reaction(*base_curves_, base_soil_, pile_, U[b], U[b + 1]);
  }

  MonopileState state(const VecX& U, const MonopileLoad& load) const {
    MonopileState s;
    s.load = load;
    s.v_head = U[0], s.psi_head = U[1];
    s.v_ground = U[ground()], s.psi_ground = U[ground() + 1];
    const BaseReaction b = base(U);
    s.H_B = b.H.value, s.M_B = b.M.value;
    double T = load.H, M = load.M;
    for (std::size_t n = 0; n < line_.z.size(); ++n) {
      MonopileSection c;
      c.z = line_.z[n], c.v = U[2 * int(n)], c.psi = U[2 * int(n) + 1], c.T = T, c.M = M;
      if (c.z >= 0) {
        const double inside = std::min(c.z, monopile_base(m_));
        const ShaftReaction r = shaft_reaction(m_.layers[std::size_t(monopile_layer(m_, inside))].curves, monopile_soil(m_, inside), pile_, c.v, c.psi);
        c.p = r.p, c.m = r.m;
      }
      s.sections.push_back(c);
      if (n + 1 == line_.z.size()) break;
      const double l = line_.z[n + 1] - line_.z[n];
      const auto dofs = line_.of(int(n));
      BeamVector u;
      for (int i = 0; i < 5; ++i) u[i] = U[dofs[std::size_t(i)]];
      M += T * l;
      for (const SoilGauss& g : elements_[n].soil) {
        const ShaftReaction r = shaft_reaction(*g.curves, g.point, pile_, g.shapes.v.dot(u), g.shapes.psi.dot(u));
        T -= g.w * r.p;
        M -= g.w * (r.p * (line_.z[n + 1] - g.point.z) + r.m);
      }
    }
    return s;
  }

 private:
  struct SoilGauss {
    double w;
    BeamShapes shapes;
    MonopileSoilPoint point;
    const MonopileCurves* curves;
  };
  struct Element {
    BeamMatrix stiffness = BeamMatrix::Zero();
    std::vector<SoilGauss> soil;
  };

  Element element(int e) const {
    const double z = line_.z[std::size_t(e)], l = line_.z[std::size_t(e) + 1] - z;
    const Monopile& p = m_.pile;
    const TubeSection tube = thin_tube(p.D, wall_thickness(p, z + l / 2));
    const double shear = p.shear_factor * p.E / (2 * (1 + p.nu)) * tube.A;
    Element out;
    for (const BeamGauss& g : beam_gauss()) {
      const BeamShapes s = beam_shapes(g.x * l, l);
      out.stiffness += g.w * l * (p.E * tube.I * s.dpsi * s.dpsi.transpose() + shear * s.gamma * s.gamma.transpose());
      const double depth = z + g.x * l;
      if (depth > 0)
        out.soil.push_back({g.w * l, s, monopile_soil(m_, depth), &m_.layers[std::size_t(monopile_layer(m_, depth))].curves});
    }
    return out;
  }

  const MonopileModel& m_;
  PileSize pile_;
  BeamLine line_;
  int ground_ = 0;
  std::vector<Element> elements_;
  MonopileSoilPoint base_soil_;
  const MonopileCurves* base_curves_ = nullptr;
};

struct Point {
  VecX U;
  double factor = 0;
  int iterations = 0;
};

enum class Control { Load, Displacement };
class Equilibrium {
 public:
  Equilibrium(const Assembly& a, const MonopileLoad& load, Control control, double D)
      : a_(a), control_(control), D_(D), n_(a.unknowns()), P_(VecX::Zero(n_)) {
    P_[a.head()] = load.H, P_[a.head() + 1] = load.M;
  }

  bool reach(double target, Point& at) const {
    Point p = at;
    std::vector<Term> K;
    VecX R = residual(p, target, K);
    Eigen::SparseMatrix<double> B(n_ + 1, n_ + 1);
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    for (int it = 1; it <= kNewtonIterations; ++it) {
      B.setFromTriplets(K.begin(), K.end());
      solver.compute(B);
      if (solver.info() != Eigen::Success) return false;
      const VecX d = solver.solve(R);
      if (!d.allFinite()) return false;
      p.U += d.head(n_), p.factor += d[n_];
      if (correction(d) < kNewtonTolerance) {
        p.iterations = it, at = std::move(p);
        return true;
      }
      R = residual(p, target, K);
    }
    return false;
  }

 private:
  VecX residual(const Point& p, double target, std::vector<Term>& K) const {
    VecX F, R(n_ + 1);
    a_.internal(p.U, F, K);
    R.head(n_) = p.factor * P_ - F;
    for (int i : {a_.head(), a_.head() + 1})
      if (P_[i] != 0) K.emplace_back(i, n_, -P_[i]);
    const int controlled = control_ == Control::Load ? n_ : a_.ground();
    K.emplace_back(n_, controlled, 1);
    R[n_] = target - (control_ == Control::Load ? p.factor : p.U[controlled]);
    return R;
  }
  bool is_displacement(int i) const { return i < a_.shears() && i % 2 == 0; }
  double correction(const VecX& d) const {
    double c = 0;
    for (int i = 0; i < n_; ++i) c = std::max(c, std::fabs(is_displacement(i) ? d[i] / D_ : d[i]));
    return c;
  }

  const Assembly& a_;
  Control control_;
  double D_;
  int n_;
  VecX P_;
};

std::vector<MonopileState> path(const MonopileModel& m, const MonopileLoad& load, Control control, const std::vector<double>& targets) {
  validate(m);
  need(load.H != 0 || load.M != 0, "la charge en tête est nulle");
  need(!targets.empty(), "aucun état n'est demandé");
  for (std::size_t i = 0; i < targets.size(); ++i)
    need(targets[i] > (i ? targets[i - 1] : 0) && std::isfinite(targets[i]), "les états demandés doivent être positifs et croissants");
  const Assembly a(m);
  const Equilibrium equilibrium(a, load, control, m.pile.D);
  Point p{VecX::Zero(a.unknowns()), 0, 0};
  std::vector<MonopileState> out;
  double from = 0;
  for (double target : targets) {
    double done = 0, step = 1;
    int iterations = 0;
    while (done < 1) {
      const double next = std::min(done + step, 1.0);
      if (equilibrium.reach(from + (target - from) * next, p)) {
        done = next, iterations += p.iterations;
        step *= 2;
      } else if ((step /= 2) < kSmallestStep) {
        const double reached = from + (target - from) * done;
        throw ConvergenceError(control == Control::Load
                                   ? "monopieu : le sol n'équilibre pas la charge demandée au-delà de " + std::to_string(reached) + " fois sa valeur"
                                   : "monopieu : pas d'équilibre au-delà d'un déplacement de " + std::to_string(reached) + " m au niveau du sol",
                               iterations, std::nullopt, p.factor);
      }
    }
    MonopileState s = a.state(p.U, {p.factor * load.H, p.factor * load.M});
    s.iterations = iterations;
    out.push_back(std::move(s));
    from = target;
  }
  return out;
}

}

double DepthProfile::at(double z) const {
  if (points.empty()) return 0;
  if (z <= points.front().first) return points.front().second;
  for (std::size_t i = 1; i < points.size(); ++i)
    if (z <= points[i].first) {
      const auto& [z0, a] = points[i - 1];
      const auto& [z1, b] = points[i];
      return a + (b - a) * (z - z0) / (z1 - z0);
    }
  return points.back().second;
}

void validate(const MonopileModel& m) {
  const Monopile& p = m.pile;
  need(p.D > 0 && p.L > 0, "le diamètre D et la longueur L doivent être positifs");
  need(p.h >= 0, "la hauteur h de la tête doit être positive ou nulle");
  need(p.E > 0 && p.nu >= 0 && p.nu < 0.5, "E doit être positif et nu compris dans [0 ; 0,5[");
  need(p.shear_factor > 0, "le coefficient de cisaillement doit être positif");
  need(!p.wall.empty(), "l'épaisseur du tube est à donner");
  for (std::size_t i = 0; i < p.wall.size(); ++i) {
    need(p.wall[i].t > 0 && p.wall[i].t < p.D / 2, "l'épaisseur du tube doit être comprise dans ]0 ; D/2[");
    need(i == 0 || p.wall[i].top > p.wall[i - 1].top, "les tronçons d'épaisseur doivent se suivre de la tête à la base");
  }
  need(m.elements >= 2 && m.elements <= kMostElements, "le nombre d'éléments doit être compris dans [2 ; 1000]");
  need(!m.layers.empty() && m.layers.front().top == 0, "la première couche part de la surface du sol, z = 0");
  for (std::size_t i = 0; i < m.layers.size(); ++i) {
    const MonopileLayer& l = m.layers[i];
    need(i == 0 || l.top > m.layers[i - 1].top, "les couches doivent se suivre vers le bas");
    need(l.submerged_weight > 0, "le poids volumique déjaugé de la couche " + quoted(l.name) + " doit être positif");
    validate(l.curves);
    if (uses_undrained_strength(l.curves)) validate_profile(l.s_u, "s_u", l.name);
    if (is_pisa(l.curves)) validate_profile(l.G_0, "G_0", l.name);
  }
}

std::vector<std::string> monopile_warnings(const MonopileModel& m) {
  std::vector<std::string> out;
  if (std::none_of(m.layers.begin(), m.layers.end(), [](const MonopileLayer& l) { return is_pisa(l.curves); })) return out;
  const double slenderness = m.pile.L / m.pile.D, eccentricity = m.pile.h / m.pile.D;
  if (slenderness < kLeastSlenderness || slenderness > kLargestSlenderness)
    out.push_back("L/D sort de l'intervalle [2 ; 6] sur lequel les courbes PISA publiées ont été calibrées.");
  if (eccentricity < kLeastEccentricity || eccentricity > kLargestEccentricity)
    out.push_back("h/D sort de l'intervalle [5 ; 15] sur lequel les courbes PISA publiées ont été calibrées.");
  return out;
}

double wall_thickness(const Monopile& pile, double z) {
  double t = pile.wall.front().t;
  for (const WallThickness& w : pile.wall)
    if (w.top <= z) t = w.t;
  return t;
}

double monopile_base(const MonopileModel& m) { return std::nextafter(m.pile.L, 0); }

int monopile_layer(const MonopileModel& m, double z) {
  int k = 0;
  while (k + 1 < int(m.layers.size()) && m.layers[std::size_t(k) + 1].top <= z) ++k;
  return k;
}

MonopileSoilPoint monopile_soil(const MonopileModel& m, double z) {
  MonopileSoilPoint s;
  s.z = z;
  const int k = monopile_layer(m, z);
  for (int i = 0; i <= k; ++i) {
    const double bottom = i < k ? m.layers[std::size_t(i) + 1].top : z;
    s.sigma_v += m.layers[std::size_t(i)].submerged_weight * (bottom - m.layers[std::size_t(i)].top);
  }
  s.s_u = m.layers[std::size_t(k)].s_u.at(z), s.G_0 = m.layers[std::size_t(k)].G_0.at(z);
  return s;
}

std::vector<MonopileState> monopile_under_load(const MonopileModel& m, const MonopileLoad& load, const std::vector<double>& shares) {
  return path(m, load, Control::Load, shares);
}

std::vector<MonopileState> monopile_pushover(const MonopileModel& m, const MonopileLoad& load, const std::vector<double>& v_ground) {
  return path(m, load, Control::Displacement, v_ground);
}

std::vector<std::pair<double, double>> monopile_reaction_curve(const MonopileModel& m, MonopileComponent c, double z, double x_max, int points) {
  validate(m);
  const bool at_base = c == MonopileComponent::H_B || c == MonopileComponent::M_B;
  need(at_base || (z > 0 && z <= m.pile.L), "la profondeur de la courbe doit être comprise dans ]0 ; L]");
  need(x_max > 0 && points >= 2, "la courbe demande une étendue positive et deux points au moins");
  if (const auto* pisa = std::get_if<PisaCurves>(&m.layers[std::size_t(monopile_layer(m, z))].curves))
    need(c != MonopileComponent::m || pisa->by == PisaCurves::Normalisation::UndrainedStrength,
         "le moment réparti d'un sable suit la pression p : il n'a pas de courbe propre");
  const double depth = at_base ? monopile_base(m) : z;
  const MonopileCurves& curves = m.layers[std::size_t(monopile_layer(m, depth))].curves;
  const MonopileSoilPoint soil = monopile_soil(m, depth);
  const PileSize pile{m.pile.D, m.pile.L};
  std::vector<std::pair<double, double>> out;
  for (int i = 0; i < points; ++i) {
    const double x = x_max * i / (points - 1);
    double y = 0;
    switch (c) {
      case MonopileComponent::p: y = shaft_reaction(curves, soil, pile, x, 0).p; break;
      case MonopileComponent::m: y = shaft_reaction(curves, soil, pile, 0, x).m; break;
      case MonopileComponent::H_B: y = base_reaction(curves, soil, pile, x, 0).H.value; break;
      case MonopileComponent::M_B: y = base_reaction(curves, soil, pile, 0, x).M.value; break;
    }
    out.push_back({x, y});
  }
  return out;
}

std::string monopile_curves_csv(const MonopileModel& m, const std::vector<double>& depths, double v_max, double psi_max, int points) {
  std::string out = "composante;z [m];x [m ou rad];reaction [N/m, N, N m ou m]\n";
  const auto rows = [&](const char* name, double z, const std::vector<std::pair<double, double>>& curve) {
    if (std::all_of(curve.begin(), curve.end(), [](const auto& c) { return c.second == 0; })) return;
    char line[128];
    for (const auto& [x, y] : curve) {
      std::snprintf(line, sizeof line, "%s;%.6g;%.9g;%.9g\n", name, z, x, y);
      out += line;
    }
  };
  const PileSize pile{m.pile.D, m.pile.L};
  for (double z : depths) {
    rows("p", z, monopile_reaction_curve(m, MonopileComponent::p, z, v_max, points));
    const MonopileCurves& curves = m.layers[std::size_t(monopile_layer(m, z))].curves;
    const auto* pisa = std::get_if<PisaCurves>(&curves);
    if (!pisa) continue;
    if (pisa->by == PisaCurves::Normalisation::UndrainedStrength) {
      rows("m", z, monopile_reaction_curve(m, MonopileComponent::m, z, psi_max, points));
      continue;
    }
    const MonopileSoilPoint soil = monopile_soil(m, z);
    std::vector<std::pair<double, double>> lever;
    for (int i = 0; i < points; ++i) {
      const double psi = psi_max * i / (points - 1);
      const ShaftReaction r = shaft_reaction(curves, soil, pile, v_max, psi);
      lever.push_back({psi, r.p > 0 ? r.m / r.p : 0});
    }
    rows("m/|p|", z, lever);
  }
  rows("H_B", m.pile.L, monopile_reaction_curve(m, MonopileComponent::H_B, m.pile.L, v_max, points));
  rows("M_B", m.pile.L, monopile_reaction_curve(m, MonopileComponent::M_B, m.pile.L, psi_max, points));
  return out;
}

}
