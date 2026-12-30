#include "grain/geo/structure_temperature.h"

#include <cmath>

#include "grain/core.h"
#include "grain/geo/embedded_beam.h"
#include "grain/geo/structure_model.h"

namespace grain::geo {

namespace {

double at_nodes(const ShapeVector& N, const std::vector<int>& nodes, const std::vector<double>& T) {
  double out = 0;
  for (std::size_t j = 0; j < nodes.size(); ++j) out += N(static_cast<Eigen::Index>(j)) * T[static_cast<std::size_t>(nodes[j])];
  return out;
}

std::vector<SectionTemperature> of_plate(const PlateElement& el, const std::vector<double>& T) {
  std::vector<SectionTemperature> out;
  for (const LinePoint& g : el.points)
    out.push_back({at_nodes(g.N, el.nodes, T), el.faces ? at_nodes(g.N, (*el.faces)[0], T) - at_nodes(g.N, (*el.faces)[1], T) : 0.0});
  return out;
}

std::map<StructureElementId, const SectionExpansion*> expansions(const StructureSetup& setup) {
  std::map<StructureElementId, const SectionExpansion*> out;
  for (const PlateElement& el : setup.plates) out[id_of(el)] = &el.expansion;
  for (const GeogridElement& el : setup.geogrids) out[id_of(el)] = &el.expansion;
  for (const EmbeddedElement& el : setup.embedded) out[id_of(el)] = &el.expansion;
  return out;
}

void require_valid(bool ok, const std::string& msg) {
  if (!ok) throw Error("projet géotechnique : " + msg);
}

template <class Heated, class Finite>
void validate_heating(std::size_t count, std::size_t objects, const std::vector<bool>& active, const std::string& what, Heated heated,
                      Finite finite) {
  require_valid(count == 0 || count == objects, what + " : un terme par élément de structure");
  for (std::size_t i = 0; i < count; ++i) {
    require_valid(finite(i), what + " : changement de température non fini");
    require_valid(!heated(i) || (i < active.size() && active[i]),
                  what + " : température donnée à un élément inactif (" + std::to_string(i) + ")");
  }
}

}

SectionStrain SectionExpansion::strain(const SectionTemperature& change) const {
  return {alpha * change.mean, thickness > 0 ? -alpha * change.difference / thickness : 0.0};
}

SectionExpansion plate_expansion(const PlateMaterial& m) {
  return {m.expansion, m.thermal_thickness.value_or(std::sqrt(12 * m.EI / m.EA))};
}

StructureTemperatures structure_temperatures(const StructureSetup& setup, const std::vector<double>& T) {
  StructureTemperatures out;
  for (const PlateElement& el : setup.plates) out[id_of(el)] = of_plate(el, T);
  for (const GeogridElement& el : setup.geogrids)
    for (const LinePoint& g : el.points) out[id_of(el)].push_back({at_nodes(g.N, el.nodes, T), 0});
  for (const EmbeddedElement& el : setup.embedded)
    for (const HostPoint& h : el.hosts) out[id_of(el)].push_back({at_nodes(h.N, h.nodes, T), 0});
  return out;
}

StructureTemperatures combined(const StructureTemperatures& a, double factor, const StructureTemperatures& b) {
  StructureTemperatures out = a;
  for (auto& [id, points] : out) {
    const std::vector<SectionTemperature>& other = b.at(id);
    for (std::size_t g = 0; g < points.size(); ++g)
      points[g].mean += factor * other[g].mean, points[g].difference += factor * other[g].difference;
  }
  return out;
}

StructureStrains thermal_strains(const StructureSetup& setup, const StructureTemperatures& T0, const StructureTemperatures& T1) {
  const auto expansion = expansions(setup);
  StructureStrains out;
  for (const auto& [id, points] : combined(T1, -1, T0))
    for (const SectionTemperature& change : points) out[id].push_back(expansion.at(id)->strain(change));
  return out;
}

void validate_structure_heating(const Project& p, const Phase& ph, const std::string& who) {
  const Structures& s = p.structures;
  const auto& plates = ph.plate_heating;
  const auto& anchors = ph.anchor_heating;
  const auto& beams = ph.embedded_heating;
  if (plates.empty() && anchors.empty() && beams.empty()) return;
  validate_heating(
      plates.size(), s.plates.size(), ph.plate_active, who + ", plaque", [&](std::size_t i) { return plates[i].change != 0 || plates[i].difference != 0; },
      [&](std::size_t i) { return std::isfinite(plates[i].change) && std::isfinite(plates[i].difference); });
  validate_heating(
      anchors.size(), s.anchors.size(), ph.anchor_active, who + ", ancrage", [&](std::size_t i) { return anchors[i] != 0; },
      [&](std::size_t i) { return std::isfinite(anchors[i]); });
  validate_heating(
      beams.size(), s.embedded_beams.size(), ph.embedded_active, who + ", pieu ancré", [&](std::size_t i) { return beams[i] != 0; },
      [&](std::size_t i) { return std::isfinite(beams[i]); });
  for (std::size_t i = 0; i < anchors.size(); ++i)
    require_valid(anchors[i] == 0 || i >= ph.anchor_prestress.size() || !ph.anchor_prestress[i],
                  who + " : un ancrage mis en tension garde son effort ; donner sa température dans une phase suivante");
}

}
