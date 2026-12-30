#include "grain/geo/heat_system.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "grain/errors.h"
#include "grain/geo/flow_system.h"
#include "grain/geo/hydraulic.h"
#include "grain/geo/mesh_edges.h"
#include "grain/geo/mesh_locator.h"

namespace grain::geo {

namespace {

constexpr double kStefanBoltzmann = 5.670374419e-8;
constexpr double kPecletBound = 1;
constexpr double kNaturalTolerance = 1e-9;

void check(bool ok, const std::string& msg) { require(ok, "thermique : " + msg); }

using Triplets = std::vector<Eigen::Triplet<double>>;

double weighted(double reference, const FlowTimeFunction& f, const HeatSystem::Step& s) {
  double v = reference + s.theta * time_variation(f, s.t1);
  if (s.theta < 1) v += (1 - s.theta) * time_variation(f, s.t0);
  return v;
}

void check_function(const FlowTimeFunction& f, const std::string& who) {
  try {
    (void)time_variation(f, 0.0);
  } catch (const Error& e) {
    check(false, who + " : " + e.what());
  }
}

struct SupportEdge {
  std::vector<Point2> x;
  std::vector<int> nodes;
  double from = 0, to = 0;
};

std::vector<SupportEdge> edges_on(const FlowField& field, const LineSupport& support, double tol, double length) {
  std::vector<SupportEdge> out;
  for (const FlowFieldEdge& e : field.edges) {
    if (!std::all_of(e.geometry.begin(), e.geometry.end(), [&](const Point2& p) { return support.contains(p, tol); })) continue;
    SupportEdge s{e.geometry, e.nodes, support.parameter(e.geometry.front()), support.parameter(e.geometry.back())};
    if (s.from > s.to) {
      std::swap(s.from, s.to);
      std::reverse(s.x.begin(), s.x.end()), std::reverse(s.nodes.begin(), s.nodes.end());
    }
    out.push_back(std::move(s));
  }
  std::sort(out.begin(), out.end(), [](const SupportEdge& a, const SupportEdge& b) { return a.from < b.from; });
  out.erase(std::unique(out.begin(), out.end(),
                        [&](const SupportEdge& a, const SupportEdge& b) { return std::fabs(a.from - b.from) * length <= tol; }),
            out.end());
  return out;
}

void add(Triplets& K, const std::vector<int>& rows, const std::vector<int>& cols, const Eigen::MatrixXd& M, double factor = 1) {
  for (std::size_t i = 0; i < rows.size(); ++i)
    for (std::size_t j = 0; j < cols.size(); ++j)
      K.emplace_back(rows[i], cols[j], factor * M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
}
Eigen::VectorXd gather(const Eigen::VectorXd& X, const std::vector<int>& nodes) {
  Eigen::VectorXd v(static_cast<Eigen::Index>(nodes.size()));
  for (std::size_t i = 0; i < nodes.size(); ++i) v(static_cast<Eigen::Index>(i)) = X(nodes[i]);
  return v;
}
void scatter(Eigen::VectorXd& r, const std::vector<int>& nodes, const Eigen::VectorXd& v) {
  for (std::size_t i = 0; i < nodes.size(); ++i) r(nodes[i]) += v(static_cast<Eigen::Index>(i));
}

}

HeatSystem::HeatSystem(const HeatProblem& problem, bool stabilized) : problem_(problem), stabilized_(stabilized) {
  const FlowField field = unchecked_flow_field(problem_.flow);
  n_ = field.nodes.size();
  axisymmetric_ = field.axisymmetric;
  tol_ = kFlowSupportTolerance * flow_extent(field.nodes);
  check_state();
  check(problem_.materials.size() == problem_.flow.materials.size(), "un matériau thermique par matériau de l'écoulement");
  for (std::size_t k = 0; k < problem_.materials.size(); ++k) {
    validate(problem_.materials[k], "thermique : matériau " + std::to_string(k + 1));
    linear_ = linear_ && !problem_.materials[k].freezing;
    const FlowMaterial& soil = problem_.flow.materials[k];
    const std::string who = "matériau " + std::to_string(k + 1);
    check(std::isfinite(soil.k_x) && std::isfinite(soil.k_y) && soil.k_x >= 0 && soil.k_y >= 0, who + " : perméabilité < 0 [m/s]");
    check(soil.porosity >= 0 && soil.porosity < 1, who + " : la porosité doit être dans [0, 1[");
    validate(soil.hydraulic);
  }
  validate(problem_.water), validate(problem_.ice);
  linear_ = linear_ && problem_.water.model == WaterProperties::Model::Constant;
  set_interfaces(field);
  set_elements(field);
  set_boundaries(field);
  set_sources(field);
  set_pipes(field);
  number_unknowns();
}

void HeatSystem::set_interfaces(const FlowField& field) {
  master_.resize(n_);
  for (std::size_t i = 0; i < n_; ++i) master_[i] = static_cast<int>(i);
  const auto root = [this](int i) {
    while (master_[static_cast<std::size_t>(i)] != i) i = master_[static_cast<std::size_t>(i)];
    return i;
  };
  for (std::size_t k = 0; k < problem_.interfaces.size(); ++k) {
    const HeatInterface& c = problem_.interfaces[k];
    const std::string who = "interface " + std::to_string(k + 1);
    check(std::isfinite(c.conductance) && c.conductance >= 0, who + " : la conductance de contact doit être >= 0 et finie [W/m2/K]");
    check(std::any_of(field.lines.begin(), field.lines.end(), [&](const FlowFieldLineEdge& e) { return e.line == c.line; }),
          who + " : la ligne " + std::to_string(c.line + 1) + " ne porte aucune interface");
  }
  for (const FlowFieldLineEdge& e : field.lines) {
    const auto c = std::find_if(problem_.interfaces.begin(), problem_.interfaces.end(),
                                [&](const HeatInterface& i) { return i.line == e.line; });
    if (c != problem_.interfaces.end()) {
      contacts_.push_back({e.left, e.right, c->conductance * edge_mass(field.order, e.geometry, axisymmetric_)});
      continue;
    }
    for (std::size_t j = 0; j < e.left.size(); ++j) {
      const int a = root(e.left[j]), b = root(e.right[j]);
      if (a != b) master_[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
    }
  }
  for (std::size_t i = 0; i < n_; ++i) master_[i] = root(static_cast<int>(i));
  for (const Mesh::LineEdge& e : problem_.flow.mesh.line_edges)
    for (std::size_t j = 0; j < e.nodes.size(); ++j)
      if (e.nodes[j] != e.left[j] && e.nodes[j] != e.right[j]) line_nodes_.push_back({e.nodes[j], e.left[j], e.right[j]});
  for (Contact& c : contacts_)
    for (std::vector<int>* side : {&c.left, &c.right})
      for (int& i : *side) i = master_[static_cast<std::size_t>(i)];
}

PointWater HeatSystem::water(const Element& e, const ElementPoint& p) const {
  PointWater w;
  w.q.setZero();
  if (problem_.dry) {
    w.S = 0;
    return w;
  }
  const double gamma_w = problem_.flow.gamma_w;
  if (problem_.p_w.empty()) {
    w.S = hydraulic_state(e.flow->hydraulic, 0.0, gamma_w).S;
    w.theta = e.porosity * w.S;
    return w;
  }
  const auto of_nodes = [&](const std::vector<double>& v) {
    Eigen::VectorXd out(static_cast<Eigen::Index>(e.mesh_nodes.size()));
    for (std::size_t i = 0; i < e.mesh_nodes.size(); ++i)
      out(static_cast<Eigen::Index>(i)) = v[static_cast<std::size_t>(e.mesh_nodes[i])];
    return out;
  };
  w = point_water(*e.flow, p, of_nodes(problem_.p_w), gamma_w);
  if (!problem_.flow_temperature.empty())
    w.q *= mobility(*e.material, problem_.water, e.porosity, w.S, p.N.dot(of_nodes(problem_.flow_temperature)));
  return w;
}

HeatSystem::Point HeatSystem::point(const Element& e, const NaturalPoint& at) const {
  Point p;
  p.shape = element_point(triangle_element(problem_.flow.mesh.element_type), e.x, at.xi, at.eta);
  p.dV = at.weight * p.shape.J.determinant();
  if (axisymmetric_) {
    check(p.shape.x.x > 0, "point d'intégration à r <= 0 en axisymétrie");
    p.dV *= p.shape.x.x;
  }
  p.water = water(e, p.shape);
  return p;
}

void HeatSystem::set_flow(const std::vector<double>& p_w, const std::vector<double>& T) {
  problem_.p_w = p_w, problem_.flow_temperature = T;
  check_state();
  for (Element& e : elements_)
    for (Point& p : e.points) p.water = water(e, p.shape);
}

void HeatSystem::check_state() const {
  check(problem_.p_w.empty() || problem_.p_w.size() == n_, "état de l'écoulement : une pression par nœud");
  check(!problem_.dry || problem_.p_w.empty(), "un sol sec n'a pas d'état d'écoulement");
  check(problem_.flow_temperature.empty() || problem_.flow_temperature.size() == n_, "une température de l'écoulement par nœud");
  for (double v : problem_.p_w) check(std::isfinite(v), "état de l'écoulement non fini");
}

void HeatSystem::set_elements(const FlowField& field) {
  const std::vector<NaturalPoint>& rule = triangle_element(ElementType::T15).stress_points;
  active_.assign(n_, false);
  for (const FlowFieldElement& fe : field.elements) {
    Element e;
    e.flow = &problem_.flow.materials[static_cast<std::size_t>(fe.material)];
    e.material = &problem_.materials[static_cast<std::size_t>(fe.material)];
    e.porosity = e.flow->porosity;
    e.element = fe.element;
    e.cluster = problem_.flow.mesh.element_cluster[static_cast<std::size_t>(fe.element)];
    e.mesh_nodes = fe.nodes;
    for (int i : fe.nodes) {
      const auto g = static_cast<std::size_t>(i);
      e.x.push_back(field.nodes[g]);
      e.nodes.push_back(master_[g]);
      active_[static_cast<std::size_t>(master_[g])] = true;
    }
    for (const NaturalPoint& at : rule) e.points.push_back(point(e, at));
    elements_.push_back(std::move(e));
  }
}

double HeatSystem::exchange(const HeatBoundary& b) const {
  const double T = b.value - kAbsoluteZero;
  return b.exchange + 4 * b.emissivity * kStefanBoltzmann * T * T * T;
}

void HeatSystem::set_boundaries(const FlowField& field) {
  held_by_.assign(n_, -1);
  for (std::size_t b = 0; b < problem_.boundaries.size(); ++b) {
    const HeatBoundary& c = problem_.boundaries[b];
    const std::string who = "condition " + std::to_string(b + 1);
    check(std::hypot(c.b.x - c.a.x, c.b.y - c.a.y) > tol_, who + " de longueur nulle");
    check(std::isfinite(c.value) && std::isfinite(c.arc_angle), who + " : valeur non finie");
    check_function(c.variation, who);
    if (c.kind != HeatBoundary::Kind::Flux) check(c.value > kAbsoluteZero, who + " : température sous le zéro absolu");
    if (c.kind == HeatBoundary::Kind::Convection) {
      check(std::isfinite(c.exchange) && c.exchange >= 0, who + " : le coefficient d'échange h_c doit être >= 0 [W/m2/K]");
      check(c.emissivity >= 0 && c.emissivity <= 1, who + " : l'émissivité doit être dans [0, 1]");
      check(c.exchange > 0 || c.emissivity > 0, who + " : échange nul (h_c et émissivité à zéro)");
    }
    const LineSupport support(c.a, c.b, c.arc_angle, "thermique : " + who);
    bool found = false;
    for (const FlowFieldEdge& e : field.edges) {
      if (e.count != 1 ||
          !std::all_of(e.geometry.begin(), e.geometry.end(), [&](const Point2& p) { return support.contains(p, tol_); }))
        continue;
      found = true;
      std::vector<int> nodes;
      for (int i : e.nodes) nodes.push_back(master_[static_cast<std::size_t>(i)]);
      if (c.kind == HeatBoundary::Kind::Temperature) {
        for (int i : nodes) held_by_[static_cast<std::size_t>(i)] = static_cast<int>(b);
        continue;
      }
      const double h = c.kind == HeatBoundary::Kind::Convection ? exchange(c) : 0;
      const std::vector<double> f = edge_integrals(field.order, e.geometry, axisymmetric_);
      for (std::size_t j = 0; j < nodes.size(); ++j)
        boundary_loads_.push_back({static_cast<std::size_t>(nodes[j]), b, h > 0 ? -h * f[j] : f[j]});
      if (h > 0) convections_.push_back({nodes, b, h * edge_mass(field.order, e.geometry, axisymmetric_)});
    }
    check(found, who + " : aucune arête du bord du domaine actif sur son support");
  }
}

void HeatSystem::set_sources(const FlowField& field) {
  const double share = axisymmetric_ ? 1 / (2 * std::numbers::pi) : 1;
  for (std::size_t k = 0; k < problem_.sources.size(); ++k) {
    const HeatSource& s = problem_.sources[k];
    const std::string who = "source de chaleur " + std::to_string(k + 1);
    check(std::isfinite(s.power), who + " : puissance non finie");
    check_function(s.variation, who);
    switch (s.kind) {
      case HeatSource::Kind::Volume:
        check(std::any_of(elements_.begin(), elements_.end(), [&](const Element& e) { return e.cluster == s.cluster; }),
              who + " : le cluster " + std::to_string(s.cluster + 1) + " n'est pas actif");
        break;
      case HeatSource::Kind::Line: {
        const double L = std::hypot(s.b.x - s.a.x, s.b.y - s.a.y);
        check(L > tol_, who + " de longueur nulle");
        const auto edges = edges_on(field, LineSupport(s.a, s.b, 0, "thermique : " + who), tol_, L);
        check(!edges.empty(), who + " : aucune arête du maillage sur sa ligne");
        for (const SupportEdge& e : edges) {
          const std::vector<double> f = edge_integrals(field.order, e.x, false);
          for (std::size_t j = 0; j < f.size(); ++j)
            source_loads_.push_back({static_cast<std::size_t>(master_[static_cast<std::size_t>(e.nodes[j])]), k, share * f[j]});
        }
        break;
      }
      case HeatSource::Kind::Point: {
        MeshPoint best;
        double outside = 0;
        for (const FlowFieldElement& fe : field.elements) {
          double o = 0;
          const MeshPoint p = natural_point(problem_.flow.mesh, fe.element, s.a, &o);
          if (best.element < 0 ? o <= kNaturalTolerance : o < outside) best = p, outside = o;
          if (best.element >= 0 && outside <= 0) break;
        }
        check(best.element >= 0, who + " : le point est hors du sol actif");
        ShapeVector N;
        ShapeGradient dN;
        triangle_shape(triangle_element(problem_.flow.mesh.element_type), best.xi, best.eta, N, dN);
        const std::vector<int>& nodes = problem_.flow.mesh.elements[static_cast<std::size_t>(best.element)];
        for (std::size_t j = 0; j < nodes.size(); ++j)
          source_loads_.push_back({static_cast<std::size_t>(master_[static_cast<std::size_t>(nodes[j])]), k,
                                   share * N(static_cast<Eigen::Index>(j))});
        break;
      }
    }
  }
}

void HeatSystem::set_pipes(const FlowField& field) {
  const int P = field.order;
  constexpr int kPipePoints = 5;
  const GaussRule rule = gauss_legendre(kPipePoints);
  auto next = static_cast<int>(n_);
  for (std::size_t k = 0; k < problem_.exchangers.size(); ++k) {
    const HeatExchanger& c = problem_.exchangers[k];
    const std::string who = "échangeur " + std::to_string(k + 1);
    check(c.path.size() >= 2, who + " : le tube a au moins deux points");
    check(std::isfinite(c.heat_flow) && c.heat_flow > 0, who + " : le débit de chaleur G doit être > 0 [W/K]");
    check(std::isfinite(c.conductance) && c.conductance > 0, who + " : la conductance H doit être > 0 [W/m/K]");
    check(std::isfinite(c.heat_content) && c.heat_content >= 0, who + " : le contenu de chaleur C_f doit être >= 0 [J/m/K]");
    check(std::isfinite(c.spacing) && c.spacing > 0, who + " : l'espacement des tubes doit être > 0 [m]");
    check(std::isfinite(c.inlet) && c.inlet > kAbsoluteZero, who + " : température d'entrée invalide");
    check_function(c.variation, who);
    Pipe pipe;
    pipe.share = axisymmetric_ ? 1 / (2 * std::numbers::pi) : 1 / c.spacing;
    for (std::size_t s = 0; s + 1 < c.path.size(); ++s) {
      const Point2 a = c.path[s], b = c.path[s + 1];
      const double L = std::hypot(b.x - a.x, b.y - a.y);
      check(L > tol_, who + " : tronçon de longueur nulle");
      double reached = 0;
      for (const SupportEdge& e : edges_on(field, LineSupport(a, b, 0, "thermique : " + who), tol_, L)) {
        check(std::fabs(e.from - reached) * L <= tol_, who + " : le tube doit suivre des arêtes du sol actif");
        reached = e.to;
        PipeEdge pe;
        for (std::size_t j = 0; j < e.nodes.size(); ++j) {
          pe.soil.push_back(master_[static_cast<std::size_t>(e.nodes[j])]);
          if (j > 0 || pipe.fluid.empty()) pipe.fluid.push_back(next++), pipe.x.push_back(e.x[j]);
          pe.fluid.push_back(pipe.fluid.back());
        }
        const double length = (e.to - e.from) * L;
        for (std::size_t g = 0; g < rule.abscissa.size(); ++g)
          pe.points.push_back({edge_shape(P, rule.abscissa[g]), 2 / length * edge_shape_derivative(P, rule.abscissa[g]),
                               rule.weight[g] * length / 2, length / P / 2});
        pipe.edges.push_back(std::move(pe));
      }
      check(std::fabs(1 - reached) * L <= tol_, who + " : le tube doit suivre des arêtes du sol actif");
    }
    pipes_.push_back(std::move(pipe));
  }
  size_ = static_cast<std::size_t>(next);
}

void HeatSystem::number_unknowns() {
  index_.assign(size_, -1);
  for (std::size_t i = 0; i < n_; ++i)
    if (active_[i] && master_[i] == static_cast<int>(i) && held_by_[i] < 0) index_[i] = free_++;
  for (const Pipe& p : pipes_)
    for (int i : p.fluid) index_[static_cast<std::size_t>(i)] = free_++;
}

bool HeatSystem::held() const {
  return !convections_.empty() || !pipes_.empty() || std::any_of(held_by_.begin(), held_by_.end(), [](int b) { return b >= 0; });
}

Eigen::VectorXd HeatSystem::unknowns(const std::vector<double>& T) const {
  Eigen::VectorXd X(static_cast<Eigen::Index>(size_));
  for (std::size_t i = 0; i < n_; ++i) X(static_cast<Eigen::Index>(i)) = T[i];
  follow_masters(X);
  for (const Pipe& p : pipes_)
    for (const PipeEdge& e : p.edges)
      for (std::size_t j = 0; j < e.fluid.size(); ++j) X(e.fluid[j]) = X(e.soil[j]);
  return X;
}

void HeatSystem::follow_masters(Eigen::VectorXd& X) const {
  for (std::size_t i = 0; i < n_; ++i) X(static_cast<Eigen::Index>(i)) = X(master_[i]);
}

void HeatSystem::impose(Eigen::VectorXd& X, double t) const {
  for (std::size_t i = 0; i < n_; ++i) {
    if (held_by_[i] < 0) continue;
    const HeatBoundary& b = problem_.boundaries[static_cast<std::size_t>(held_by_[i])];
    X(static_cast<Eigen::Index>(i)) = b.value + time_variation(b.variation, t);
  }
  follow_masters(X);
}

HeatSystem::Flow HeatSystem::flow(const Element& e, const Point& p, double T) const {
  Flow f;
  f.state = thermal_state(*e.material, problem_.water, problem_.ice, e.porosity, p.water.S, T);
  f.water_capacity = problem_.water.density_at(T) * problem_.water.specific_heat_at(T);
  const Eigen::Vector2d& q = p.water.q;
  const double speed = q.norm();
  if (speed == 0) return f;
  const double along = q.dot(f.state.conductivity.cwiseProduct(q)) / (speed * speed);
  const double h = streamline_length(e.x, q) / triangle_element(problem_.flow.mesh.element_type).order;
  f.peclet = f.water_capacity * speed * h / (2 * along);
  if (stabilized_ && f.peclet > kPecletBound) f.tau = supg_tau(speed, along / f.water_capacity, h);
  return f;
}

void HeatSystem::add_elements(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Step& s, Eigen::VectorXd& r,
                              Triplets* K) const {
  std::vector<double> volume_source(static_cast<std::size_t>(problem_.flow.mesh.cluster_count), 0.0);
  for (const HeatSource& q : problem_.sources)
    if (q.kind == HeatSource::Kind::Volume) volume_source[static_cast<std::size_t>(q.cluster)] += weighted(q.power, q.variation, s);
  const double latent = problem_.ice.latent_heat * problem_.ice.density;
  for (const Element& e : elements_) {
    const Eigen::VectorXd T1 = gather(X, e.nodes), T0 = gather(previous, e.nodes);
    const Eigen::VectorXd T = s.theta * T1 + (1 - s.theta) * T0;
    const Eigen::Index nn = T1.size();
    const double Q = volume_source[static_cast<std::size_t>(e.cluster)];
    Eigen::VectorXd re = Eigen::VectorXd::Zero(nn);
    Eigen::MatrixXd Ke;
    if (K) Ke = Eigen::MatrixXd::Zero(nn, nn);
    for (const Point& p : e.points) {
      const Flow f = flow(e, p, p.shape.N.dot(T));
      const Eigen::VectorXd stream = p.shape.grad * p.water.q;
      const Eigen::VectorXd advect = f.water_capacity * stream;
      const Eigen::VectorXd W = p.shape.N + f.tau * stream;
      const Eigen::MatrixXd flux = p.shape.grad * f.state.conductivity.asDiagonal();
      re += p.dV * (W * (advect.dot(T) - Q) + flux * (p.shape.grad.transpose() * T));
      Eigen::VectorXd conduction;
      if (f.tau > 0) {
        conduction.resize(nn);
        for (Eigen::Index j = 0; j < nn; ++j) {
          const Eigen::Matrix2d& H = p.shape.hessian[static_cast<std::size_t>(j)];
          conduction(j) = -f.state.conductivity(0) * H(0, 0) - f.state.conductivity(1) * H(1, 1);
          if (axisymmetric_) conduction(j) -= flux(j, 0) / p.shape.x.x;
        }
        re += p.dV * f.tau * stream * conduction.dot(T);
      }
      if (K) {
        Ke += s.theta * p.dV * (W * advect.transpose() + flux * p.shape.grad.transpose());
        if (f.tau > 0) Ke += s.theta * p.dV * f.tau * stream * conduction.transpose();
      }
      if (!s.transient) continue;
      const double end = p.shape.N.dot(T1), start = p.shape.N.dot(T0);
      const ThermalState now = thermal_state(*e.material, problem_.water, problem_.ice, e.porosity, p.water.S, end);
      const ThermalState before = thermal_state(*e.material, problem_.water, problem_.ice, e.porosity, p.water.S, start);
      const double heat = now.capacity * (end - start) - latent * e.porosity * (now.ice - before.ice);
      re += p.dV * heat / s.dt() * W;
      if (K) Ke += p.dV * (now.capacity - latent * e.porosity * now.ice_slope) / s.dt() * W * p.shape.N.transpose();
    }
    scatter(r, e.nodes, re);
    if (K) add(*K, e.nodes, e.nodes, Ke);
  }
}

void HeatSystem::add_edges(const Eigen::VectorXd& T, const Step& s, Eigen::VectorXd& r, Triplets* K) const {
  for (const Convection& c : convections_) {
    scatter(r, c.nodes, c.M * gather(T, c.nodes));
    if (K) add(*K, c.nodes, c.nodes, c.M, s.theta);
  }
  for (const Contact& c : contacts_) {
    if (!active_[static_cast<std::size_t>(c.left[1])] || !active_[static_cast<std::size_t>(c.right[1])]) continue;
    const Eigen::VectorXd f = c.M * (gather(T, c.left) - gather(T, c.right));
    scatter(r, c.left, f), scatter(r, c.right, -f);
    if (!K) continue;
    add(*K, c.left, c.left, c.M, s.theta), add(*K, c.right, c.right, c.M, s.theta);
    add(*K, c.left, c.right, c.M, -s.theta), add(*K, c.right, c.left, c.M, -s.theta);
  }
}

void HeatSystem::add_pipes(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Step& s, Eigen::VectorXd& r,
                           Triplets* K) const {
  for (std::size_t k = 0; k < pipes_.size(); ++k) {
    const HeatExchanger& c = problem_.exchangers[k];
    const int first = pipes_[k].fluid.front();
    r(first) += c.heat_flow * (s.theta * X(first) + (1 - s.theta) * previous(first) - weighted(c.inlet, c.variation, s));
    if (K) K->emplace_back(first, first, s.theta * c.heat_flow);
    for (const PipeEdge& e : pipes_[k].edges) {
      const Eigen::VectorXd now = gather(X, e.fluid), before = gather(previous, e.fluid);
      const Eigen::VectorXd fluid = s.theta * now + (1 - s.theta) * before;
      const Eigen::VectorXd soil = s.theta * gather(X, e.soil) + (1 - s.theta) * gather(previous, e.soil);
      Eigen::VectorXd rf = Eigen::VectorXd::Zero(fluid.size()), rs = rf;
      for (const PipePoint& p : e.points) {
        const Eigen::VectorXd W = p.N + p.upwind * p.dN;
        const double gap = p.N.dot(soil - fluid);
        double balance = c.heat_flow * p.dN.dot(fluid) - c.conductance * gap;
        if (s.transient) balance += c.heat_content * p.N.dot(now - before) / s.dt();
        rf += p.weight * balance * W;
        rs += p.weight * pipes_[k].share * c.conductance * gap * p.N;
        if (!K) continue;
        Eigen::VectorXd slope = s.theta * (c.heat_flow * p.dN + c.conductance * p.N);
        if (s.transient) slope += c.heat_content / s.dt() * p.N;
        add(*K, e.fluid, e.fluid, p.weight * W * slope.transpose());
        add(*K, e.fluid, e.soil, -s.theta * p.weight * c.conductance * W * p.N.transpose());
        const Eigen::MatrixXd M = s.theta * p.weight * pipes_[k].share * c.conductance * p.N * p.N.transpose();
        add(*K, e.soil, e.soil, M), add(*K, e.soil, e.fluid, M, -1);
      }
      scatter(r, e.fluid, rf), scatter(r, e.soil, rs);
    }
  }
}

void HeatSystem::add_loads(const Step& s, Eigen::VectorXd& r) const {
  for (const UnitLoad& u : boundary_loads_) {
    const HeatBoundary& b = problem_.boundaries[u.source];
    r(static_cast<Eigen::Index>(u.node)) += u.value * weighted(b.value, b.variation, s);
  }
  for (const UnitLoad& u : source_loads_) {
    const HeatSource& q = problem_.sources[u.source];
    r(static_cast<Eigen::Index>(u.node)) -= u.value * weighted(q.power, q.variation, s);
  }
}

Eigen::VectorXd HeatSystem::residual(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Step& step,
                                     Eigen::SparseMatrix<double>* tangent) const {
  Eigen::VectorXd r = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(size_));
  Triplets K;
  Triplets* k = tangent ? &K : nullptr;
  add_elements(X, previous, step, r, k);
  add_edges(step.theta * X + (1 - step.theta) * previous, step, r, k);
  add_pipes(X, previous, step, r, k);
  add_loads(step, r);
  if (tangent) {
    tangent->resize(static_cast<Eigen::Index>(size_), static_cast<Eigen::Index>(size_));
    tangent->setFromTriplets(K.begin(), K.end());
  }
  return r;
}

HeatSolution HeatSystem::solution(const Eigen::VectorXd& X, const Eigen::VectorXd& previous, const Eigen::VectorXd& r,
                                  const Step& step) const {
  HeatSolution out;
  out.time = step.t1;
  out.T.assign(X.data(), X.data() + n_);
  for (const LineNode& l : line_nodes_) {
    double sum = 0;
    int sides = 0;
    for (int side : {l.left, l.right})
      if (active_[static_cast<std::size_t>(master_[static_cast<std::size_t>(side)])]) sum += out.T[static_cast<std::size_t>(side)], ++sides;
    if (sides > 0) out.T[static_cast<std::size_t>(l.node)] = sum / sides;
  }
  Eigen::VectorXd f = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(size_));
  for (const UnitLoad& u : boundary_loads_) {
    const HeatBoundary& b = problem_.boundaries[u.source];
    f(static_cast<Eigen::Index>(u.node)) += u.value * weighted(b.value, b.variation, step);
  }
  const Eigen::VectorXd T = step.theta * X + (1 - step.theta) * previous;
  for (const Convection& c : convections_) scatter(f, c.nodes, c.M * gather(T, c.nodes));
  out.outflow.assign(n_, 0.0);
  for (std::size_t i = 0; i < n_; ++i)
    out.outflow[i] = f(static_cast<Eigen::Index>(i)) - (held_by_[i] >= 0 ? r(static_cast<Eigen::Index>(i)) : 0.0);
  if (step.transient) {
    const double latent = problem_.ice.latent_heat * problem_.ice.density;
    for (const Element& e : elements_) {
      const Eigen::VectorXd T1 = gather(X, e.nodes), T0 = gather(previous, e.nodes);
      for (const Point& p : e.points) {
        const double end = p.shape.N.dot(T1), start = p.shape.N.dot(T0);
        const ThermalState now = thermal_state(*e.material, problem_.water, problem_.ice, e.porosity, p.water.S, end);
        const ThermalState before = thermal_state(*e.material, problem_.water, problem_.ice, e.porosity, p.water.S, start);
        out.stored += p.dV * (now.capacity * (end - start) - latent * e.porosity * (now.ice - before.ice));
      }
    }
  }
  for (std::size_t k = 0; k < pipes_.size(); ++k) {
    HeatExchangerState h;
    h.x = pipes_[k].x;
    for (int i : pipes_[k].fluid) h.T.push_back(X(i));
    h.outlet = h.T.back();
    for (const PipeEdge& e : pipes_[k].edges)
      for (const PipePoint& p : e.points)
        h.extracted += p.weight * problem_.exchangers[k].conductance * p.N.dot(gather(X, e.soil) - gather(X, e.fluid));
    out.exchangers.push_back(std::move(h));
  }
  return out;
}

std::vector<HeatPoint> HeatSystem::points(const std::vector<double>& T) const {
  check(T.size() == n_, "une température par nœud");
  const Eigen::VectorXd X = unknowns(T);
  std::vector<HeatPoint> out;
  for (const Element& e : elements_) {
    const Eigen::VectorXd Te = gather(X, e.nodes);
    for (const NaturalPoint& at : triangle_element(problem_.flow.mesh.element_type).stress_points) {
      const Point p = point(e, at);
      const double t = p.shape.N.dot(Te);
      const Flow f = flow(e, p, t);
      const Eigen::Vector2d q = -f.state.conductivity.cwiseProduct(p.shape.grad.transpose() * Te);
      out.push_back({e.element, p.shape.x, t, f.state.ice, {q(0), q(1)}, f.peclet});
    }
  }
  return out;
}

}
