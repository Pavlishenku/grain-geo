#include "grain/geo/flow_system.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kWaterMolarMass = 0.018015;
constexpr double kGasConstant = 8.314462618;
constexpr double kWaterDensity = 1000.0;
constexpr double kCelsiusOffset = 273.15;

constexpr double kNoFlowFraction = 1e-9;
constexpr int kEdgeGaussPoints = 5;

void check(bool ok, const std::string& msg) {
  if (!ok) throw Error("écoulement : " + msg);
}

void validate_material(const FlowMaterial& m, std::size_t k) {
  const std::string who = "matériau " + std::to_string(k + 1) + " : ";
  check(std::isfinite(m.k_x) && std::isfinite(m.k_y) && m.k_x > 0 && m.k_y > 0,
        who + "les perméabilités k_x et k_y doivent être > 0 [m/s]");
  check(std::isfinite(m.porosity) && m.porosity > 0 && m.porosity < 1, who + "la porosité doit être dans ]0, 1[");
  check(!m.specific_storage || (std::isfinite(*m.specific_storage) && *m.specific_storage >= 0),
        who + "l'emmagasinement spécifique doit être >= 0 [1/m]");
  validate(m.hydraulic);
}

void validate(const FlowTimeFunction& f, const std::string& who) {
  using K = FlowTimeFunction::Kind;
  switch (f.kind) {
    case K::Constant: return;
    case K::Linear: check(std::isfinite(f.rate), who + " : pente non finie"); return;
    case K::Harmonic:
      check(std::isfinite(f.amplitude) && std::isfinite(f.phase), who + " : amplitude ou phase non finie");
      check(std::isfinite(f.period) && f.period > 0, who + " : la période doit être > 0 [s]");
      return;
    case K::Table:
      check(!f.times.empty() && f.times.size() == f.values.size(), who + " : tableau vide ou de longueurs inégales");
      for (std::size_t k = 0; k < f.times.size(); ++k) {
        check(std::isfinite(f.times[k]) && std::isfinite(f.values[k]), who + " : valeur non finie dans le tableau");
        check(k == 0 || f.times[k] > f.times[k - 1], who + " : les instants du tableau croissent strictement");
      }
      return;
  }
}

void validate_climate(const FlowBoundary& c, const std::string& who) {
  check(std::isfinite(c.precipitation) && c.precipitation >= 0 && std::isfinite(c.potential_evaporation) &&
            c.potential_evaporation >= 0,
        who + " : la précipitation et l'évaporation potentielle doivent être finies et >= 0 [m/s]");
  validate(c.precipitation_variation, who + " : précipitation");
  validate(c.evaporation_variation, who + " : évaporation potentielle");
  check(c.air_humidity >= 0 && c.air_humidity < 1, who + " : humidité relative de l'air hors de [0, 1[");
  check(std::isfinite(c.temperature) && c.temperature > -kCelsiusOffset,
        who + " : température de l'air non finie ou sous le zéro absolu [°C]");
}

double specific_storage(const FlowMaterial& m, double gamma_w) {
  return m.specific_storage.value_or(gamma_w * m.porosity / kWaterBulkModulus);
}

struct EdgePoint {
  ShapeVector N;
  double w = 0;
};
std::vector<EdgePoint> edge_points(int order, const std::vector<Point2>& x, bool axisymmetric) {
  const int P = static_cast<int>(x.size()) - 1;
  const GaussRule rule = gauss_legendre(kEdgeGaussPoints);
  std::vector<EdgePoint> out;
  for (std::size_t g = 0; g < rule.abscissa.size(); ++g) {
    const ShapeVector Ng = edge_shape(P, rule.abscissa[g]);
    const ShapeVector dN = edge_shape_derivative(P, rule.abscissa[g]);
    double px = 0, dx = 0, dy = 0;
    for (int j = 0; j <= P; ++j) {
      px += Ng(j) * x[static_cast<std::size_t>(j)].x;
      dx += dN(j) * x[static_cast<std::size_t>(j)].x, dy += dN(j) * x[static_cast<std::size_t>(j)].y;
    }
    out.push_back({edge_shape(order, rule.abscissa[g]), rule.weight[g] * std::hypot(dx, dy) * (axisymmetric ? px : 1.0)});
  }
  return out;
}

bool on_support(const LineSupport& support, const std::vector<Point2>& x, double tol) {
  return std::all_of(x.begin(), x.end(), [&](const Point2& q) { return support.contains(q, tol); });
}

}

double flow_extent(const std::vector<Point2>& nodes) {
  double xmin = nodes[0].x, xmax = xmin, ymin = nodes[0].y, ymax = ymin;
  for (const Point2& q : nodes) {
    xmin = std::min(xmin, q.x), xmax = std::max(xmax, q.x);
    ymin = std::min(ymin, q.y), ymax = std::max(ymax, q.y);
  }
  return std::max(xmax - xmin, ymax - ymin);
}

std::vector<double> edge_integrals(int order, const std::vector<Point2>& x, bool axisymmetric) {
  std::vector<double> out(static_cast<std::size_t>(order + 1), 0.0);
  for (const EdgePoint& g : edge_points(order, x, axisymmetric))
    for (int j = 0; j <= order; ++j) out[static_cast<std::size_t>(j)] += g.w * g.N(j);
  return out;
}

Eigen::MatrixXd edge_mass(int order, const std::vector<Point2>& x, bool axisymmetric) {
  const int n = order + 1;
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n, n);
  for (const EdgePoint& g : edge_points(order, x, axisymmetric)) M += g.w * (g.N.head(n) * g.N.head(n).transpose());
  return M;
}

double time_variation(const FlowTimeFunction& f, double t) {
  using K = FlowTimeFunction::Kind;
  validate(f, "fonction du temps");
  switch (f.kind) {
    case K::Constant: return 0.0;
    case K::Linear: return f.rate * t;
    case K::Harmonic: return f.amplitude * std::sin(2 * std::numbers::pi * t / f.period + f.phase);
    case K::Table: {
      if (t <= f.times.front()) return f.values.front();
      if (t >= f.times.back()) return f.values.back();
      const auto k = static_cast<std::size_t>(std::upper_bound(f.times.begin(), f.times.end(), t) - f.times.begin());
      const double s = (t - f.times[k - 1]) / (f.times[k] - f.times[k - 1]);
      return (1 - s) * f.values[k - 1] + s * f.values[k];
    }
  }
  return 0.0;
}

EvaporationFactor evaporation_factor(double p_w, double air_humidity, double temperature) {
  if (p_w >= 0) return {1.0, 0.0};
  const double c = kWaterMolarMass / (kWaterDensity * kGasConstant * (temperature + kCelsiusOffset));
  const double h_s = std::exp(c * p_w);
  const double f = (h_s - air_humidity) / (1 - air_humidity);
  if (f <= 0) return {0.0, 0.0};
  return {f, h_s * c / (1 - air_humidity)};
}

FlowField mesh_flow_field(const FlowProblem& p) {
  for (std::size_t k = 0; k < p.materials.size(); ++k) validate_material(p.materials[k], k);
  return unchecked_flow_field(p);
}

FlowField unchecked_flow_field(const FlowProblem& p) {
  const Mesh& mesh = p.mesh;
  check(!mesh.nodes.empty() && !mesh.elements.empty(), "maillage vide");
  check(std::isfinite(p.gamma_w) && p.gamma_w > 0, "gamma_w doit être > 0");
  check(static_cast<int>(p.cluster_material.size()) == mesh.cluster_count, "un matériau (ou -1) par groupe du maillage");
  const TriangleElement& el = triangle_element(mesh.element_type);
  FlowField f;
  f.order = el.order;
  f.axisymmetric = p.axisymmetric;
  f.nodes = mesh.nodes;
  std::vector<bool> active(mesh.elements.size(), false);
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    const int m = p.cluster_material[static_cast<std::size_t>(mesh.element_cluster[e])];
    check(m < static_cast<int>(p.materials.size()), "numéro de matériau hors de la liste");
    if (m < 0) continue;
    active[e] = true;
    const FlowMaterial& mat = p.materials[static_cast<std::size_t>(m)];
    const double c_w = specific_storage(mat, p.gamma_w) / p.gamma_w;
    FlowFieldElement fe{static_cast<int>(e), m, mesh.elements[e], {}};
    std::vector<Point2> x;
    for (int i : fe.nodes) x.push_back(mesh.nodes[static_cast<std::size_t>(i)]);
    for (const StressPointGeometry& g : triangle_geometry(el, x, p.axisymmetric)) {
      FlowFieldPoint gp{g.N, ShapeGradient(el.nodes, 2), g.dV, g.x, c_w};
      for (int i = 0; i < el.nodes; ++i) gp.grad(i, 0) = g.B(0, 2 * i), gp.grad(i, 1) = g.B(1, 2 * i + 1);
      fe.points.push_back(gp);
    }
    f.elements.push_back(std::move(fe));
  }
  check(!f.elements.empty(), "aucun groupe actif");
  const auto position = [&](const std::vector<int>& nodes) {
    std::vector<Point2> x;
    for (int i : nodes) x.push_back(mesh.nodes[static_cast<std::size_t>(i)]);
    return x;
  };
  for (const auto& [ed, count] : active_edges(mesh, active)) f.edges.push_back({position(ed.nodes), ed.nodes, count});
  for (const Mesh::LineEdge& le : mesh.line_edges)
    if (le.left != le.right) f.lines.push_back({le.line, le.left, le.right, position(le.left)});
  return f;
}

FlowSystem::FlowSystem(FlowField field, std::vector<FlowMaterial> materials, FlowConditions conditions, double gamma_w)
    : field_(std::move(field)),
      materials_(std::move(materials)),
      conditions_(std::move(conditions)),
      gamma_w_(gamma_w),
      n_(field_.nodes.size()) {
  check(n_ > 0 && !field_.elements.empty(), "aucun groupe actif");
  check(std::isfinite(gamma_w_) && gamma_w_ > 0, "gamma_w doit être > 0");
  const double L = flow_extent(field_.nodes);
  tol_ = kFlowSupportTolerance * L;
  double k_max = 0;
  for (const FlowMaterial& m : materials_) k_max = std::max({k_max, m.k_x, m.k_y});
  no_flow_ = kNoFlowFraction * k_max * (field_.axisymmetric ? L * L : L);
  set_interfaces();
  node_active_.assign(n_, false);
  for (FlowFieldElement& fe : field_.elements)
    for (int& i : fe.nodes) {
      i = static_cast<int>(master_[static_cast<std::size_t>(i)]);
      node_active_[static_cast<std::size_t>(i)] = true;
    }
  fixed_.assign(n_, false);
  switching_.assign(n_, false);
  bounded_.assign(n_, false);
  held_.assign(n_, Held::Free);
  switch_value_.assign(n_, 0.0);
  bound_max_.assign(n_, 0.0);
  bound_min_.assign(n_, 0.0);
  value_.assign(n_, 0.0);
  load_.assign(n_, 0.0);
  flux_.assign(n_, 0.0);
  potential_evaporation_.assign(n_, 0.0);
  climate_humidity_.assign(n_, 0.0);
  climate_temperature_.assign(n_, 0.0);
  set_boundaries();
  set_wells();
  set_values(0.0, 0.0, 1.0);
}

void FlowSystem::set_values(double t_new, double t_old, double theta) {
  const auto weighted = [&](double reference, const FlowTimeFunction& f) {
    return reference + theta * time_variation(f, t_new) + (1 - theta) * time_variation(f, t_old);
  };
  for (const HeadNode& h : heads_) {
    const FlowBoundary& c = conditions_.boundaries[h.boundary];
    value_[h.node] = gamma_w_ * (c.head + time_variation(c.variation, t_new) - h.y);
  }
  std::fill(load_.begin(), load_.end(), 0.0);
  std::fill(flux_.begin(), flux_.end(), 0.0);
  std::vector<double> flux(conditions_.boundaries.size()), discharge(conditions_.wells.size());
  std::vector<double> evaporation(conditions_.boundaries.size(), 0.0);
  for (std::size_t b = 0; b < flux.size(); ++b) {
    const FlowBoundary& c = conditions_.boundaries[b];
    if (c.kind == FlowBoundary::Kind::Climate) {
      flux[b] = -std::max(0.0, weighted(c.precipitation, c.precipitation_variation));
      evaporation[b] = std::max(0.0, weighted(c.potential_evaporation, c.evaporation_variation));
    } else {
      flux[b] = weighted(c.flux, c.variation);
    }
  }
  std::fill(potential_evaporation_.begin(), potential_evaporation_.end(), 0.0);
  for (const UnitLoad& u : evaporation_units_) potential_evaporation_[u.node] += evaporation[u.source] * u.value;
  for (std::size_t w = 0; w < discharge.size(); ++w)
    discharge[w] = weighted(conditions_.wells[w].discharge, conditions_.wells[w].variation);
  for (const UnitLoad& u : flux_units_) {
    const double q = flux[u.source] * u.value;
    load_[u.node] += q, flux_[u.node] += q;
  }
  for (const UnitLoad& u : well_units_) {
    const double q = discharge[u.source] * u.value;
    load_[u.node] += q, flux_[u.node] += q;
  }
}

FlowSystem::Assembly FlowSystem::assemble(const std::vector<double>& p, const std::vector<double>* previous, double dt,
                                          double theta, const std::vector<double>* explicit_part) const {
  Assembly a;
  a.r = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n_));
  a.stored = a.r;
  a.gravity = a.r;
  const double gw = gamma_w_;
  const double weight = previous ? theta : 1.0;
  for (const FlowFieldElement& fe : field_.elements) {
    const int nn = static_cast<int>(fe.nodes.size());
    Eigen::VectorXd pe(nn), pn(nn);
    for (int i = 0; i < nn; ++i) {
      pe(i) = p[static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(i)])];
      pn(i) = previous ? (*previous)[static_cast<std::size_t>(fe.nodes[static_cast<std::size_t>(i)])] : 0.0;
    }
    Eigen::MatrixXd Ke = Eigen::MatrixXd::Zero(nn, nn), Ce = Eigen::MatrixXd::Zero(nn, nn);
    Eigen::VectorXd re = Eigen::VectorXd::Zero(nn), se = Eigen::VectorXd::Zero(nn), ge = Eigen::VectorXd::Zero(nn);
    const FlowMaterial& m = materials_[static_cast<std::size_t>(fe.material)];
    for (const FlowFieldPoint& gp : fe.points) {
      const double pw = gp.N.head(nn).dot(pe);
      const HydraulicState s = hydraulic_state(m.hydraulic, pw, gw);
      Eigen::MatrixXd kg(nn, 2);
      kg.col(0) = gp.grad.col(0) * (gp.mobility * s.k_rel * m.k_x / gw);
      kg.col(1) = gp.grad.col(1) * (gp.mobility * s.k_rel * m.k_y / gw);
      const Eigen::Vector2d gradp(gp.grad.col(0).dot(pe), gp.grad.col(1).dot(pe));
      const Eigen::Vector2d drive(gradp(0), gradp(1) + gw);
      Ke += weight * gp.dV * (kg * gp.grad.transpose());
      re += weight * gp.dV * (kg * drive);
      ge += weight * gp.dV * gw * kg.col(1).cwiseAbs();
      if (previous) {
        const double pw_n = gp.N.head(nn).dot(pn);
        const HydraulicState sn = hydraulic_state(m.hydraulic, pw_n, gw);
        const double stored = m.porosity * (s.S - sn.S) + s.S * gp.compressibility * (pw - pw_n);
        const double c = m.porosity * s.dS_dpw + s.S * gp.compressibility;
        se += gp.N.head(nn) * (stored * gp.dV);
        Ce += (c * gp.dV) * (gp.N.head(nn) * gp.N.head(nn).transpose());
        a.storage += stored * gp.dV;
      }
    }
    re += se / dt;
    Ke += Ce / dt;
    for (int i = 0; i < nn; ++i) {
      const int I = fe.nodes[static_cast<std::size_t>(i)];
      a.r(I) += re(i);
      a.stored(I) += se(i);
      a.gravity(I) += ge(i);
      for (int j = 0; j < nn; ++j) {
        const int J = fe.nodes[static_cast<std::size_t>(j)];
        a.K.emplace_back(I, J, Ke(i, j));
        if (previous) a.C.emplace_back(I, J, Ce(i, j));
      }
    }
  }
  for (const FlowLink& l : links_) {
    const int nn = static_cast<int>(l.left.size());
    for (int j = 0; j < nn; ++j) {
      const auto L = static_cast<std::size_t>(l.left[static_cast<std::size_t>(j)]);
      const auto R = static_cast<std::size_t>(l.right[static_cast<std::size_t>(j)]);
      double jump = 0;
      for (int k = 0; k < nn; ++k) {
        const double c = weight * l.leakance / gw * l.M(j, k);
        const auto Lk = static_cast<std::size_t>(l.left[static_cast<std::size_t>(k)]);
        const auto Rk = static_cast<std::size_t>(l.right[static_cast<std::size_t>(k)]);
        jump += c * (p[Lk] - p[Rk]);
        a.K.emplace_back(L, Lk, c), a.K.emplace_back(L, Rk, -c);
        a.K.emplace_back(R, Lk, -c), a.K.emplace_back(R, Rk, c);
      }
      a.r(static_cast<Eigen::Index>(L)) += jump, a.r(static_cast<Eigen::Index>(R)) -= jump;
    }
  }
  for (std::size_t i = 0; i < n_; ++i) {
    a.r(static_cast<Eigen::Index>(i)) += load_[i];
    if (explicit_part) a.r(static_cast<Eigen::Index>(i)) += (1 - theta) * (*explicit_part)[i];
    if (potential_evaporation_[i] > 0) {
      const EvaporationFactor e = evaporation_factor(p[i], climate_humidity_[i], climate_temperature_[i]);
      a.r(static_cast<Eigen::Index>(i)) += potential_evaporation_[i] * e.f;
      a.K.emplace_back(i, i, potential_evaporation_[i] * e.derivative);
    }
  }
  return a;
}

double FlowSystem::node_flux(std::size_t i, const std::vector<double>& p) const {
  if (potential_evaporation_[i] <= 0) return flux_[i];
  return flux_[i] + potential_evaporation_[i] * evaporation_factor(p[i], climate_humidity_[i], climate_temperature_[i]).f;
}

std::vector<double> FlowSystem::conduction(const std::vector<double>& p) const {
  std::vector<double> out(n_, 0.0);
  const Assembly a = assemble(p, nullptr, 1.0, 1.0, nullptr);
  for (std::size_t i = 0; i < n_; ++i) out[i] = a.r(static_cast<Eigen::Index>(i)) - node_flux(i, p);
  return out;
}

void FlowSystem::impose(std::vector<double>& p) const {
  for (std::size_t i = 0; i < n_; ++i) {
    if (!node_active_[i]) p[i] = 0;
    else if (fixed_[i]) p[i] = value_[i];
  }
  for (std::size_t i = 0; i < n_; ++i)
    if (master_[i] != i) p[i] = p[master_[i]];
}

bool FlowSystem::update_switching(const std::vector<double>& p, const std::vector<double>& outflow) {
  bool changed = false;
  for (std::size_t i = 0; i < n_; ++i) {
    if (switching_[i]) {
      if (fixed_[i] && outflow[i] < 0) fixed_[i] = false, changed = true;
      else if (!fixed_[i] && p[i] > switch_value_[i]) fixed_[i] = true, value_[i] = switch_value_[i], changed = true;
    } else if (bounded_[i]) {
      const Held before = held_[i];
      if (held_[i] == Held::Free) {
        if (p[i] > bound_max_[i]) held_[i] = Held::Max;
        else if (p[i] < bound_min_[i]) held_[i] = Held::Min;
      } else if ((held_[i] == Held::Max && outflow[i] < node_flux(i, p)) ||
                 (held_[i] == Held::Min && outflow[i] > node_flux(i, p))) {
        held_[i] = Held::Free;
      }
      if (held_[i] == before) continue;
      changed = true;
      fixed_[i] = held_[i] != Held::Free;
      if (held_[i] == Held::Max) value_[i] = bound_max_[i];
      if (held_[i] == Held::Min) value_[i] = bound_min_[i];
    }
  }
  return changed;
}

void FlowSystem::set_compressibility(const std::vector<std::vector<double>>& c) {
  for (FlowFieldElement& fe : field_.elements)
    for (std::size_t i = 0; i < fe.points.size(); ++i)
      fe.points[i].compressibility = c[static_cast<std::size_t>(fe.element)][i];
}

void FlowSystem::set_mobility(const std::vector<std::vector<double>>& m) {
  for (FlowFieldElement& fe : field_.elements)
    for (std::size_t i = 0; i < fe.points.size(); ++i) fe.points[i].mobility = m[static_cast<std::size_t>(fe.element)][i];
}

void FlowSystem::hold_switching() {
  for (std::size_t i = 0; i < n_; ++i)
    if (switching_[i]) fixed_[i] = true, value_[i] = switch_value_[i];
}

bool FlowSystem::any_fixed() const {
  for (std::size_t i = 0; i < n_; ++i)
    if (node_active_[i] && (fixed_[i] || switching_[i])) return true;
  return false;
}

std::vector<double> FlowSystem::outflow(const Eigen::VectorXd& r, const std::vector<double>& p) const {
  std::vector<double> out(n_, 0.0);
  for (std::size_t i = 0; i < n_; ++i) {
    const double q = node_flux(i, p);
    out[i] = fixed(i) ? -(r(static_cast<Eigen::Index>(i)) - q) : q;
  }
  return out;
}

double FlowSystem::balance(const std::vector<double>& out, double stored_rate) const {
  double in = 0, gone = 0, total = stored_rate;
  for (double q : out) (q > 0 ? gone : in) += std::abs(q), total += q;
  const double scale = std::max({in, gone, std::abs(stored_rate), no_flow_});
  return scale > 0 ? std::abs(total) / scale : 0.0;
}

void FlowSystem::set_interfaces() {
  master_.resize(n_);
  for (std::size_t i = 0; i < n_; ++i) master_[i] = i;
  const auto root = [this](std::size_t i) {
    while (master_[i] != i) i = master_[i];
    return i;
  };
  for (std::size_t k = 0; k < conditions_.interfaces.size(); ++k) {
    const FlowInterface& fi = conditions_.interfaces[k];
    const std::string who = "interface d'écoulement " + std::to_string(k + 1);
    check(!std::isnan(fi.leakance) && fi.leakance >= 0, who + " : la conductance transversale doit être >= 0 [1/s]");
    bool found = false;
    for (const FlowFieldLineEdge& le : field_.lines) {
      if (le.line != fi.line) continue;
      found = true;
      if (std::isinf(fi.leakance)) {
        for (std::size_t j = 0; j < le.left.size(); ++j) {
          const std::size_t a = root(static_cast<std::size_t>(le.left[j])), b = root(static_cast<std::size_t>(le.right[j]));
          if (a != b) master_[std::max(a, b)] = std::min(a, b);
        }
      } else {
        links_.push_back({le.left, le.right, fi.leakance, edge_mass(field_.order, le.geometry, field_.axisymmetric)});
      }
    }
    check(found, who + " : la ligne " + std::to_string(fi.line + 1) + " ne porte aucune interface");
  }
  for (std::size_t i = 0; i < n_; ++i) master_[i] = root(i);
  for (FlowLink& l : links_)
    for (std::vector<int>* side : {&l.left, &l.right})
      for (int& i : *side) i = static_cast<int>(master_[static_cast<std::size_t>(i)]);
}

void FlowSystem::set_boundaries() {
  for (std::size_t b = 0; b < conditions_.boundaries.size(); ++b) {
    const FlowBoundary& c = conditions_.boundaries[b];
    const std::string who = "condition " + std::to_string(b + 1);
    check(std::hypot(c.b.x - c.a.x, c.b.y - c.a.y) > tol_, who + " de longueur nulle");
    check(std::isfinite(c.head) && std::isfinite(c.flux) && std::isfinite(c.arc_angle), who + " : valeur non finie");
    validate(c.variation, who);
    check(c.variation.kind == FlowTimeFunction::Kind::Constant || c.kind == FlowBoundary::Kind::Head ||
              c.kind == FlowBoundary::Kind::Flux || c.kind == FlowBoundary::Kind::Infiltration,
          who + " : une fonction du temps ne s'applique qu'à une charge ou un flux imposé");
    const bool bounded = c.kind == FlowBoundary::Kind::Infiltration || c.kind == FlowBoundary::Kind::Climate;
    check(!bounded || (std::isfinite(c.h_max) && c.h_max >= 0 && !std::isnan(c.s_max) && c.s_max >= 0),
          who + " : la lame d'eau h_max et la succion s_max doivent être >= 0 [m]");
    if (c.kind == FlowBoundary::Kind::Climate) validate_climate(c, who);
    check(!c.drain_head || std::isfinite(*c.drain_head), who + " : charge de drain non finie");
    const LineSupport support(c.a, c.b, c.arc_angle, "écoulement : " + who);
    bool found = false;
    for (const FlowFieldEdge& ed : field_.edges) {
      if ((ed.count != 1 && c.kind != FlowBoundary::Kind::Drain) || !on_support(support, ed.geometry, tol_)) continue;
      found = true;
      switch (c.kind) {
        case FlowBoundary::Kind::Head:
          for (int i : ed.nodes) {
            const std::size_t n = master_[static_cast<std::size_t>(i)];
            const auto at = std::find_if(heads_.begin(), heads_.end(), [n](const HeadNode& h) { return h.node == n; });
            if (at == heads_.end()) heads_.push_back({n, b, field_.nodes[n].y});
            else at->boundary = b;
            fixed_[n] = true;
            switching_[n] = false;
          }
          break;
        case FlowBoundary::Kind::Flux:
        case FlowBoundary::Kind::Infiltration:
        case FlowBoundary::Kind::Climate: {
          const std::vector<double> f = edge_integrals(field_.order, ed.geometry, field_.axisymmetric);
          for (std::size_t j = 0; j < ed.nodes.size(); ++j) {
            const std::size_t n = master_[static_cast<std::size_t>(ed.nodes[j])];
            flux_units_.push_back({n, b, f[j]});
            if (c.kind == FlowBoundary::Kind::Climate) {
              evaporation_units_.push_back({n, b, f[j]});
              climate_humidity_[n] = c.air_humidity, climate_temperature_[n] = c.temperature;
            }
          }
          if (bounded)
            for (int i : ed.nodes) {
              const std::size_t n = master_[static_cast<std::size_t>(i)];
              bounded_[n] = true, switching_[n] = false;
              bound_max_[n] = gamma_w_ * c.h_max, bound_min_[n] = -gamma_w_ * c.s_max;
            }
          break;
        }
        case FlowBoundary::Kind::Seepage:
        case FlowBoundary::Kind::Drain:
          for (int i : ed.nodes) {
            const std::size_t n = master_[static_cast<std::size_t>(i)];
            if (fixed_[n]) continue;
            switching_[n] = true, bounded_[n] = false;
            switch_value_[n] = c.drain_head ? gamma_w_ * (*c.drain_head - field_.nodes[n].y) : 0.0;
          }
          break;
      }
    }
    check(found, who + " : aucune arête du maillage sur son support" +
                     (c.kind == FlowBoundary::Kind::Drain ? "" : " au bord du domaine actif"));
  }
  for (std::size_t i = 0; i < n_; ++i)
    if (fixed_[i]) switching_[i] = false, bounded_[i] = false;
}

void FlowSystem::set_wells() {
  for (std::size_t w = 0; w < conditions_.wells.size(); ++w) {
    const FlowWell& well = conditions_.wells[w];
    const std::string who = "puits " + std::to_string(w + 1);
    const double L = std::hypot(well.b.x - well.a.x, well.b.y - well.a.y);
    check(L > tol_, who + " : crépine de longueur nulle");
    check(std::isfinite(well.discharge), who + " : débit non fini");
    check(!well.h_min || std::isfinite(*well.h_min), who + " : charge minimale non finie");
    validate(well.variation, who);
    const double per_length = 1.0 / L / (field_.axisymmetric ? 2 * std::numbers::pi : 1.0);
    const LineSupport support(well.a, well.b, 0.0, "écoulement : " + who);
    bool found = false;
    for (const FlowFieldEdge& ed : field_.edges) {
      if (!on_support(support, ed.geometry, tol_)) continue;
      found = true;
      const std::vector<double> f = edge_integrals(field_.order, ed.geometry, false);
      for (std::size_t j = 0; j < ed.nodes.size(); ++j)
        well_units_.push_back({master_[static_cast<std::size_t>(ed.nodes[j])], w, per_length * f[j]});
      if (well.h_min)
        for (int i : ed.nodes) {
          const std::size_t n = master_[static_cast<std::size_t>(i)];
          if (fixed_[n]) continue;
          bounded_[n] = true, switching_[n] = false;
          bound_max_[n] = std::numeric_limits<double>::infinity();
          bound_min_[n] = gamma_w_ * (*well.h_min - field_.nodes[n].y);
        }
    }
    check(found, who + " : aucune arête du maillage sur sa crépine");
  }
}

}
