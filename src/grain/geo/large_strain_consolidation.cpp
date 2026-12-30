#include "grain/geo/large_strain_consolidation.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/errors.h"

namespace grain::geo {

namespace {

constexpr double kReferenceStress = 1e3;
const double kStage = 1 - 1 / std::sqrt(2.0);
constexpr int kNewtonIterations = 25;
constexpr double kNewtonTolerance = 1e-10;
constexpr double kLargestChange = 0.5;
constexpr double kSafety = 0.9, kMostGrowth = 3, kMostReduction = 0.2;
constexpr double kFirstStep = 1e-6;
constexpr double kSmallestStep = 1e-14;

struct Segment {
  double x0, y0, x1, y1;
};
Segment segment_of(const std::vector<std::pair<double, double>>& table, double value, double (*x)(const std::pair<double, double>&), bool rising) {
  std::size_t i = 1;
  while (i + 1 < table.size() && (rising ? value > x(table[i]) : value < x(table[i]))) ++i;
  return {table[i - 1].first, table[i - 1].second, table[i].first, table[i].second};
}

double first(const std::pair<double, double>& p) { return p.first; }
double second(const std::pair<double, double>& p) { return p.second; }

struct Cells {
  std::vector<int> lift;
  std::vector<double> V, W;
};

class Column {
 public:
  Column(const SlurryDeposit& d, int cells) : d_(d), n_(cells) {}

  const SlurryLift& lift(std::size_t i) const { return d_.lifts[static_cast<std::size_t>(cells.lift[i])]; }
  const SlurryMaterial& material(std::size_t i) const { return d_.materials[static_cast<std::size_t>(lift(i).material)]; }
  double submerged(std::size_t i) const { return (material(i).G_s - 1) * d_.gamma_w; }
  std::size_t size() const { return cells.V.size(); }

  void add(int l) {
    const SlurryLift& lift = d_.lifts[static_cast<std::size_t>(l)];
    const double V = lift.duration > 0 ? 0.0 : lift.solids() / n_;
    for (int i = 0; i < n_; ++i) cells.lift.push_back(l), cells.V.push_back(V), cells.W.push_back(V * lift.e_0);
    e.resize(size(), lift.e_0);
    growing = lift.duration > 0;
  }
  double rate() const { return growing ? lift(size() - 1).solids() / lift(size() - 1).duration : 0.0; }
  std::vector<double> solids_after(double dt) const {
    std::vector<double> V = cells.V;
    if (growing)
      for (std::size_t i = V.size() - static_cast<std::size_t>(n_); i < V.size(); ++i) V[i] += rate() * dt / n_;
    return V;
  }
  double surface_stress(double q) const {
    const std::size_t top = size() - 1;
    return std::max(q, material(top).compressibility.stress(lift(top).e_0));
  }
  double base_stress(const std::vector<double>& V, double q) const {
    double sum = surface_stress(q);
    for (std::size_t i = 0; i < V.size(); ++i) sum += submerged(i) * V[i];
    return sum;
  }

  Cells cells;
  std::vector<double> e;
  bool growing = false;

  struct Rates {
    std::vector<double> F, lower, diagonal, upper;
  };
  Rates rates(const std::vector<double>& V, const std::vector<double>& at, double q) const {
    const std::size_t n = V.size();
    std::vector<double> s(n), ds(n), R(n), dR(n);
    for (std::size_t i = 0; i < n; ++i) {
      const SlurryMaterial& m = material(i);
      s[i] = m.compressibility.stress(at[i]), ds[i] = m.compressibility.stress_derivative(at[i]);
      const double k = m.permeability.at(at[i]);
      R[i] = 0.5 * d_.gamma_w * V[i] * (1 + at[i]) / k;
      dR[i] = 0.5 * d_.gamma_w * V[i] / k * (1 - (1 + at[i]) * m.permeability.derivative(at[i]) / k);
    }
    Rates out{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
    const std::size_t none = n;
    const auto face = [&](std::size_t below, std::size_t above, double flow, double d_below, double d_above) {
      if (below != none) {
        out.F[below] += flow, out.diagonal[below] += d_below;
        if (above != none) out.upper[below] += d_above;
      }
      if (above != none) {
        out.F[above] -= flow, out.diagonal[above] -= d_above;
        if (below != none) out.lower[above] -= d_below;
      }
    };
    const std::size_t start = growing ? n - static_cast<std::size_t>(n_) : n;
    for (std::size_t i = 0; i + 1 < n; ++i) {
      const double R2 = R[i] + R[i + 1];
      const double v = (s[i + 1] - s[i] + 0.5 * (submerged(i) * V[i] + submerged(i + 1) * V[i + 1])) / R2;
      const double speed = i >= start ? rate() * static_cast<double>(i + 1 - start) / n_ : 0.0;
      face(i, i + 1, 0.5 * speed * (at[i] + at[i + 1]) - v, 0.5 * speed + (ds[i] + v * dR[i]) / R2,
           0.5 * speed - (ds[i + 1] - v * dR[i + 1]) / R2);
    }
    const std::size_t top = n - 1;
    const double v = (surface_stress(q) - s[top] + 0.5 * submerged(top) * V[top]) / R[top];
    face(top, none, rate() * lift(top).e_0 - v, (ds[top] + v * dR[top]) / R[top], 0);
    if (d_.drained_base) {
      const double out_of_base = (s[0] - base_stress(V, q) + 0.5 * submerged(0) * V[0]) / R[0];
      face(none, 0, -out_of_base, 0, -(ds[0] - out_of_base * dR[0]) / R[0]);
    }
    return out;
  }

  bool solve_stage(const std::vector<double>& W_0, const std::vector<double>& V, double a_dt, double q, std::vector<double>& at,
                   std::vector<double>& F) const {
    const std::size_t n = V.size();
    std::vector<double> c(n), x(n);
    for (int it = 0; it < kNewtonIterations; ++it) {
      const Rates r = rates(V, at, q);
      for (std::size_t i = 0; i < n; ++i) {
        const double lower = i > 0 ? -a_dt * r.lower[i] : 0.0;
        const double pivot = V[i] - a_dt * r.diagonal[i] - (i > 0 ? lower * c[i - 1] : 0.0);
        c[i] = -a_dt * r.upper[i] / pivot;
        x[i] = (W_0[i] + a_dt * r.F[i] - V[i] * at[i] - (i > 0 ? lower * x[i - 1] : 0.0)) / pivot;
      }
      for (std::size_t i = n - 1; i-- > 0;) x[i] -= c[i] * x[i + 1];
      double change = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
        const double most = kLargestChange * at[i];
        at[i] += std::clamp(x[i], -most, most);
        change = std::max(change, std::fabs(x[i]) / (1 + at[i]));
      }
      if (change <= kNewtonTolerance) {
        F.resize(n);
        for (std::size_t i = 0; i < n; ++i) F[i] = (V[i] * at[i] - W_0[i]) / a_dt;
        return true;
      }
    }
    return false;
  }

 private:
  const SlurryDeposit& d_;
  int n_;
};

void require(bool ok, const std::string& message) {
  if (!ok) throw Error("consolidation en grandes déformations : " + message);
}

double surcharge_at(const SlurryDeposit& d, double t) {
  double q = 0;
  for (const SurchargeStep& s : d.surcharge)
    if (s.time <= t) q = s.q;
  return q;
}

SlurryProfile profile_of(const Column& c, double time, double q) {
  SlurryProfile out;
  out.time = time;
  double above = c.base_stress(c.cells.V, q), z = 0, y = 0;
  for (std::size_t i = 0; i < c.size(); ++i) {
    const double V = c.cells.V[i], e = c.e[i];
    const SlurryMaterial& m = c.material(i);
    SlurryPoint p;
    p.lift = c.cells.lift[i];
    p.solids = z + 0.5 * V, p.elevation = y + 0.5 * V * (1 + e), p.e = e;
    p.effective_stress = m.compressibility.stress(e);
    p.excess_pressure = above - 0.5 * c.submerged(i) * V - p.effective_stress;
    p.k = m.permeability.at(e);
    out.points.push_back(p);
    above -= c.submerged(i) * V, z += V, y += V * (1 + e);
  }
  return out;
}

SlurryStep step_of(const SlurryDeposit& d, const Column& c, double time, double q) {
  SlurryStep out;
  out.time = time;
  for (std::size_t i = 0; i < c.size(); ++i) {
    out.height += c.cells.V[i] * (1 + c.e[i]);
    out.deposited_height += c.cells.V[i] * (1 + c.lift(i).e_0);
  }
  const Compressibility& law = c.material(0).compressibility;
  const double total = c.base_stress(c.cells.V, q);
  const double base = d.drained_base ? total : law.stress(c.e[0]) + 0.5 * c.submerged(0) * c.cells.V[0];
  out.base_excess_pressure = total - base;
  out.base_void_ratio = law.void_ratio(base);
  return out;
}

SlurryProfile hydrostatic(const SlurryDeposit& d, int cells, double& height) {
  Column c(d, cells);
  for (std::size_t l = 0; l < d.lifts.size(); ++l) {
    c.add(static_cast<int>(l));
    if (c.growing) c.cells.V = c.solids_after(d.lifts[l].duration);
  }
  const double q = d.surcharge.empty() ? 0.0 : d.surcharge.back().q;
  double sigma = c.base_stress(c.cells.V, q);
  height = 0;
  for (std::size_t i = 0; i < c.size(); ++i) {
    const double drop = c.submerged(i) * c.cells.V[i];
    c.e[i] = c.material(i).compressibility.void_ratio(sigma - 0.5 * drop);
    sigma -= drop;
    height += c.cells.V[i] * (1 + c.e[i]);
  }
  return profile_of(c, std::numeric_limits<double>::infinity(), q);
}

}

double Compressibility::void_ratio(double sigma) const {
  if (table.empty()) return A * std::pow((sigma + Z) / kReferenceStress, B);
  const Segment s = segment_of(table, sigma, first, true);
  const double share = s.x0 > 0 ? std::log(sigma / s.x0) / std::log(s.x1 / s.x0) : (sigma - s.x0) / (s.x1 - s.x0);
  return s.y0 + (s.y1 - s.y0) * share;
}

double Compressibility::stress(double e) const {
  if (table.empty()) return kReferenceStress * std::pow(e / A, 1 / B) - Z;
  const Segment s = segment_of(table, e, second, false);
  const double share = (e - s.y0) / (s.y1 - s.y0);
  return s.x0 > 0 ? s.x0 * std::pow(s.x1 / s.x0, share) : s.x0 + (s.x1 - s.x0) * share;
}

double Compressibility::stress_derivative(double e) const {
  if (table.empty()) return kReferenceStress * std::pow(e / A, 1 / B) / (B * e);
  const Segment s = segment_of(table, e, second, false);
  return (s.x0 > 0 ? stress(e) * std::log(s.x1 / s.x0) : s.x1 - s.x0) / (s.y1 - s.y0);
}

double ConsolidationPermeability::at(double e) const {
  if (table.empty()) return C * std::pow(e, D);
  const Segment s = segment_of(table, e, first, true);
  return s.y0 * std::pow(e / s.x0, std::log(s.y1 / s.y0) / std::log(s.x1 / s.x0));
}

double ConsolidationPermeability::derivative(double e) const {
  if (table.empty()) return D * at(e) / e;
  const Segment s = segment_of(table, e, first, true);
  return at(e) / e * std::log(s.y1 / s.y0) / std::log(s.x1 / s.x0);
}

void validate(const SlurryDeposit& d) {
  const auto named = [](const SlurryMaterial& m) { return "matériau « " + m.name + " » : "; };
  require(!d.lifts.empty(), "aucun dépôt");
  require(!d.materials.empty(), "aucun matériau");
  for (const SlurryMaterial& m : d.materials) {
    require(m.G_s > 1, named(m) + "la densité des grains G_s doit dépasser 1");
    const Compressibility& c = m.compressibility;
    if (c.table.empty()) {
      require(c.A > 0 && c.B < 0, named(m) + "compressibilité e = A (sigma' + Z)^B : A est positif et B négatif");
      require(c.Z >= 0, named(m) + "Z est négatif");
    } else {
      bool ok = c.table.size() >= 2 && c.table.front().first >= 0 && c.table.back().second > 0;
      for (std::size_t i = 1; ok && i < c.table.size(); ++i)
        ok = c.table[i].first > c.table[i - 1].first && c.table[i].second < c.table[i - 1].second;
      require(ok, named(m) + "la table de compressibilité a au moins deux points, sigma' croissant et e décroissant");
    }
    const ConsolidationPermeability& k = m.permeability;
    if (k.table.empty()) {
      require(k.C > 0 && k.D >= 0, named(m) + "perméabilité k = C e^D : C est positif et D positif ou nul");
    } else {
      bool ok = k.table.size() >= 2 && k.table.front().first > 0 && k.table.front().second > 0;
      for (std::size_t i = 1; ok && i < k.table.size(); ++i)
        ok = k.table[i].first > k.table[i - 1].first && k.table[i].second >= k.table[i - 1].second;
      require(ok, named(m) + "la table de perméabilité a au moins deux points, e et k croissants et positifs");
    }
  }
  for (std::size_t i = 0; i < d.lifts.size(); ++i) {
    const SlurryLift& l = d.lifts[i];
    const std::string who = "couche " + std::to_string(i + 1) + " : ";
    require(l.material >= 0 && l.material < static_cast<int>(d.materials.size()), who + "matériau inconnu");
    require(l.height > 0, who + "l'épaisseur doit être positive");
    require(l.duration >= 0, who + "la durée de mise en place est négative");
    require(l.e_0 > 0, who + "l'indice des vides de dépôt doit être positif");
    require(d.materials[static_cast<std::size_t>(l.material)].compressibility.stress(l.e_0) >= -1e-9 * kReferenceStress,
            who + "l'indice des vides de dépôt dépasse celui du sol sous une contrainte nulle : la sédimentation n'est pas calculée");
    require(i == 0 ? l.start >= 0 : l.start >= d.lifts[i - 1].start + d.lifts[i - 1].duration,
            who + "une couche commence après la fin de la précédente");
  }
  double last = -std::numeric_limits<double>::infinity();
  for (const SurchargeStep& s : d.surcharge) {
    require(s.time > last, "les instants des surcharges doivent croître");
    require(s.q >= 0, "une surcharge est négative");
    last = s.time;
  }
  require(d.gamma_w > 0, "le poids volumique de l'eau doit être positif");
  require(d.duration > d.lifts.back().start + d.lifts.back().duration, "le calcul doit finir après la mise en place de la dernière couche");
  last = d.lifts.front().start;
  for (const double t : d.output_times) {
    require(t > last && t <= d.duration, "les instants de sortie croissent, entre le premier dépôt et la fin du calcul");
    last = t;
  }
}

SlurryProfile consolidated_profile(const SlurryDeposit& d, int cells) {
  validate(d);
  require(cells > 0, "le nombre de points par couche doit être positif");
  double height = 0;
  return hydrostatic(d, cells, height);
}

double consolidated_height(const SlurryDeposit& d) {
  constexpr int kSlices = 20000;
  validate(d);
  double height = 0;
  hydrostatic(d, kSlices, height);
  return height;
}

SlurryResults consolidate(const SlurryDeposit& d, const SlurryControl& control, const SolveHooks& hooks) {
  validate(d);
  require(control.cells >= 2, "au moins deux tranches par couche");
  require(control.tolerance > 0, "la tolérance doit être positive");
  std::vector<double> events{d.duration};
  for (const SlurryLift& l : d.lifts) events.insert(events.end(), {l.start, l.start + l.duration});
  for (const SurchargeStep& s : d.surcharge) events.push_back(s.time);
  events.insert(events.end(), d.output_times.begin(), d.output_times.end());
  const double start = d.lifts.front().start;
  std::erase_if(events, [&](double t) { return t < start || t > d.duration; });
  std::sort(events.begin(), events.end());
  events.erase(std::unique(events.begin(), events.end()), events.end());

  SlurryResults out;
  Column c(d, control.cells);
  std::size_t next_lift = 0, next_output = 0;
  double t = start, q_before = 0;
  for (std::size_t event = 0; event + 1 < events.size(); ++event) {
    const std::size_t lifts_before = next_lift;
    while (next_lift < d.lifts.size() && d.lifts[next_lift].start <= t) c.add(static_cast<int>(next_lift++));
    const double q = surcharge_at(d, t), end = events[event + 1];
    if (next_lift != lifts_before || q != q_before) out.steps.push_back(step_of(d, c, t, q));
    q_before = q;
    double dt = kFirstStep * (end - t);
    while (t < end) {
      hooks.check();
      hooks.report((t - start) / (d.duration - start), "consolidation");
      if (static_cast<int>(out.steps.size()) >= control.max_steps)
        throw ConvergenceError("consolidation en grandes déformations : nombre maximal de pas atteint");
      if (dt < kSmallestStep * d.duration)
        throw ConvergenceError("consolidation en grandes déformations : aucun pas de temps ne converge");
      const bool last = t + dt * (1 + 1e-9) >= end;
      if (last) dt = end - t;
      const std::size_t n = c.size();
      std::vector<double> e = c.e, W = c.cells.W, F_1, F_2;
      const std::vector<double> V_1 = c.solids_after(kStage * dt), V_2 = c.solids_after(dt);
      bool ok = c.solve_stage(W, V_1, kStage * dt, q, e, F_1);
      if (ok) {
        for (std::size_t i = 0; i < n; ++i) W[i] += (1 - kStage) * dt * F_1[i];
        ok = c.solve_stage(W, V_2, kStage * dt, q, e, F_2);
      }
      double error = 0;
      for (std::size_t i = 0; ok && i < n; ++i)
        error = std::max(error, kStage * dt * std::fabs(F_2[i] - F_1[i]) / (V_2[i] * (1 + e[i])));
      if (!ok || error > control.tolerance) {
        dt *= ok ? std::max(kMostReduction, kSafety * std::sqrt(control.tolerance / error)) : kMostReduction;
        continue;
      }
      for (std::size_t i = 0; i < n; ++i) c.cells.W[i] = V_2[i] * e[i];
      c.cells.V = V_2, c.e = std::move(e);
      t = last ? end : t + dt;
      out.steps.push_back(step_of(d, c, t, q));
      dt *= std::min(kMostGrowth, kSafety * std::sqrt(control.tolerance / std::max(error, 1e-300)));
    }
    if (c.growing && t >= d.lifts[next_lift - 1].start + d.lifts[next_lift - 1].duration) c.growing = false;
    if (next_output < d.output_times.size() && t >= d.output_times[next_output]) {
      out.profiles.push_back(profile_of(c, t, q));
      ++next_output;
    }
  }
  if (out.profiles.empty() || out.profiles.back().time < d.duration) out.profiles.push_back(profile_of(c, t, surcharge_at(d, t)));
  out.final_profile = hydrostatic(d, control.cells, out.final_height);
  hooks.report(1, "consolidation");
  return out;
}

}
