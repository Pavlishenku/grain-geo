#include "grain/geo/fully_coupled.h"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <utility>

#include "grain/core.h"
#include "grain/geo/flow.h"
#include "grain/geo/structure_model.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

namespace {

FlowMaterial flow_material(const SoilMaterial& m) { return {m.k_x, m.k_y, m.hydraulic, m.porosity, std::nullopt}; }

bool porous(const std::vector<bool>& active, const std::vector<const SoilMaterial*>& material, std::size_t e) {
  return active[e] && carries_pore_pressure(*material[e]);
}

std::vector<Point2> positions(const Mesh& mesh, const std::vector<int>& nodes) {
  std::vector<Point2> x;
  for (int i : nodes) x.push_back(mesh.nodes[static_cast<std::size_t>(i)]);
  return x;
}

}

ActivePressure active_pressure(const HydraulicModel& m, double p_w, double gamma_w) {
  const HydraulicState s = hydraulic_state(m, p_w, gamma_w);
  if (p_w >= 0) return {p_w, s.S, 1.0};
  const double range = m.S_sat - m.S_res;
  const double chi = (s.S - m.S_res) / range;
  return {chi * p_w, s.S, chi + p_w * s.dS_dpw / range};
}

FlowSystem coupled_flow_system(const PressureField& f, const PressureFieldInput& in, bool axisymmetric,
                               const FlowConditions& conditions) {
  const Mesh& mesh = in.mesh;
  const TriangleElement& u_el = triangle_element(mesh.element_type);
  const TriangleElement& p_el = lagrange_triangle(f.order);
  FlowField field;
  field.order = f.order;
  field.axisymmetric = axisymmetric;
  field.nodes = f.position;
  std::vector<FlowMaterial> materials;
  std::map<const SoilMaterial*, int> material_index;
  std::map<std::pair<int, int>, std::size_t> edge_index;
  std::map<std::pair<int, int>, std::vector<int>> face_nodes;
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    const std::vector<int>& pn = f.element_nodes[e];
    if (pn.empty()) continue;
    const SoilMaterial& m = *in.material[e];
    const auto [it, fresh] = material_index.try_emplace(&m, static_cast<int>(materials.size()));
    if (fresh) materials.push_back(flow_material(m));
    FlowFieldElement fe{static_cast<int>(e), it->second, pn, {}};
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      const StressPointGeometry& g = in.geometry[e][qi];
      fe.points.push_back({f.N[e][qi], f.grad[e][qi].transpose(), g.dV, g.x, 0.0});
    }
    field.elements.push_back(std::move(fe));
    const auto& mesh_nodes = mesh.elements[e];
    for (int k = 0; k < 3; ++k) {
      std::vector<int> geometry, nodes;
      for (int local : triangle_edge_nodes(u_el, k)) geometry.push_back(mesh_nodes[static_cast<std::size_t>(local)]);
      for (int local : triangle_edge_nodes(p_el, k)) nodes.push_back(pn[static_cast<std::size_t>(local)]);
      face_nodes[{geometry.front(), geometry.back()}] = nodes;
      face_nodes[{geometry.back(), geometry.front()}] = std::vector<int>(nodes.rbegin(), nodes.rend());
      const auto [at, first] = edge_index.try_emplace(std::minmax(nodes.front(), nodes.back()), field.edges.size());
      if (first) field.edges.push_back({positions(mesh, geometry), nodes, 0});
      ++field.edges[at->second].count;
    }
  }
  for (const Mesh::LineEdge& le : mesh.line_edges) {
    if (le.left == le.right) continue;
    const auto left = face_nodes.find({le.left.front(), le.left.back()});
    const auto right = face_nodes.find({le.right.front(), le.right.back()});
    if (left == face_nodes.end() || right == face_nodes.end()) continue;
    field.lines.push_back({le.line, left->second, right->second, positions(mesh, le.left)});
  }
  return FlowSystem(std::move(field), std::move(materials), conditions, f.gamma_w);
}

void set_coupled_pressures(const PressureField& f, const std::vector<const SoilMaterial*>& material,
                           const std::vector<std::vector<double>>& p_steady, const std::vector<double>& p,
                           std::vector<std::vector<PointState>>& points) {
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    const std::vector<int>& pn = f.element_nodes[e];
    if (pn.empty()) continue;
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      double p_w = 0;
      for (std::size_t j = 0; j < pn.size(); ++j)
        p_w += f.N[e][qi](static_cast<Eigen::Index>(j)) * p[static_cast<std::size_t>(pn[j])];
      const ActivePressure a = active_pressure(material[e]->hydraulic, p_w, f.gamma_w);
      PointState& point = points[e][qi];
      point.p_water = p_w;
      point.saturation = a.S;
      point.p_excess = a.p_a - p_steady[e][qi];
    }
  }
}

CouplingWeights coupling_weights(const PressureField& f, const std::vector<const SoilMaterial*>& material,
                                 const std::vector<std::vector<PointState>>& points) {
  CouplingWeights w;
  w.active.resize(f.element_nodes.size());
  w.saturation.resize(f.element_nodes.size());
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    if (f.element_nodes[e].empty()) continue;
    for (const PointState& point : points[e]) {
      const ActivePressure a = active_pressure(material[e]->hydraulic, point.p_water.value_or(0.0), f.gamma_w);
      w.active[e].push_back(a.derivative);
      w.saturation[e].push_back(a.S);
    }
  }
  return w;
}

PointSuctions coupled_suctions(const PressureField& f, const std::vector<const SoilMaterial*>& material,
                               const std::vector<double>& p) {
  PointSuctions out(f.element_nodes.size());
  for (std::size_t e = 0; e < out.size(); ++e) {
    const std::vector<int>& pn = f.element_nodes[e];
    if (pn.empty() || !is_barcelona(*material[e])) continue;
    for (const Eigen::VectorXd& N : f.N[e]) {
      double p_w = 0;
      for (std::size_t j = 0; j < pn.size(); ++j) p_w += N(static_cast<Eigen::Index>(j)) * p[static_cast<std::size_t>(pn[j])];
      const ActivePressure a = active_pressure(material[e]->hydraulic, p_w, f.gamma_w);
      out[e].push_back(p_w < 0 ? PointSuction{-p_w, -a.p_a, a.derivative} : PointSuction{});
    }
  }
  return out;
}

Eigen::SparseMatrix<double> suction_coupling(const PressureField& f, const PressureFieldInput& in,
                                             const std::vector<int>& equation, int rows, const std::vector<int>& column,
                                             int columns, const std::vector<std::vector<PointState>>& points) {
  std::vector<Eigen::Triplet<double>> t;
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e) {
    const std::vector<int>& pn = f.element_nodes[e];
    if (pn.empty() || !is_barcelona(*in.material[e])) continue;
    const std::vector<int>& nodes = in.mesh.elements[e];
    for (std::size_t q = 0; q < f.N[e].size(); ++q) {
      const UnsaturatedState& u = points[e][q].barcelona;
      if (u.suction.s <= 0) continue;
      const StressPointGeometry& g = in.geometry[e][q];
      const Eigen::VectorXd force = g.B.transpose() * u.D_s * g.dV;
      for (std::size_t j = 0; j < pn.size(); ++j) {
        const int c = column[static_cast<std::size_t>(pn[j])];
        if (c < 0) continue;
        for (std::size_t i = 0; i < nodes.size(); ++i)
          for (int k = 0; k < 2; ++k)
            if (const int r = equation[static_cast<std::size_t>(node_dof(nodes[i], k))]; r >= 0)
              t.emplace_back(r, c, force(static_cast<Eigen::Index>(2 * i) + k) * f.N[e][q](static_cast<Eigen::Index>(j)));
      }
    }
  }
  Eigen::SparseMatrix<double> Q(rows, columns);
  Q.setFromTriplets(t.begin(), t.end());
  return Q;
}

std::vector<std::vector<double>> reference_flow_pressure(const Project& project, const Phase& phase,
                                                         const std::vector<std::vector<StressPointGeometry>>& geometry,
                                                         const std::vector<bool>& active,
                                                         const std::vector<const SoilMaterial*>& material,
                                                         const std::vector<std::array<int, 2>>& ties) {
  const Mesh& mesh = project.mesh;
  const FlowConditions& c = phase.flow_deformation.conditions;
  FlowProblem problem;
  problem.mesh = mesh;
  problem.axisymmetric = project.axisymmetric;
  problem.gamma_w = project.gamma_w;
  problem.cluster_material.assign(static_cast<std::size_t>(mesh.cluster_count), -1);
  std::map<const SoilMaterial*, int> material_index;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!porous(active, material, e)) continue;
    const auto [it, fresh] = material_index.try_emplace(material[e], static_cast<int>(problem.materials.size()));
    if (fresh) problem.materials.push_back(flow_material(*material[e]));
    problem.cluster_material[static_cast<std::size_t>(mesh.element_cluster[e])] = it->second;
  }
  problem.boundaries = c.boundaries;
  problem.wells = c.wells;
  problem.interfaces = c.interfaces;
  std::set<std::pair<int, int>> tied;
  for (const auto& t : ties) tied.insert(std::minmax(t[0], t[1]));
  std::set<int> listed;
  for (const FlowInterface& fi : c.interfaces) listed.insert(fi.line);
  for (const Mesh::LineEdge& le : mesh.line_edges)
    if (le.left != le.right && tied.count(std::minmax(le.left.front(), le.right.front())) > 0 &&
        listed.insert(le.line).second)
      problem.interfaces.push_back({le.line, std::numeric_limits<double>::infinity()});
  const FlowSolution steady = steady_flow(problem);
  std::vector<std::vector<double>> out(mesh.elements.size());
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    out[e].assign(geometry[e].size(), 0.0);
    if (!porous(active, material, e)) continue;
    for (std::size_t qi = 0; qi < geometry[e].size(); ++qi) {
      double p_w = 0;
      for (std::size_t i = 0; i < mesh.elements[e].size(); ++i)
        p_w += geometry[e][qi].N(static_cast<Eigen::Index>(i)) * steady.p_w[static_cast<std::size_t>(mesh.elements[e][i])];
      out[e][qi] = active_pressure(material[e]->hydraulic, p_w, project.gamma_w).p_a;
    }
  }
  return out;
}

}
