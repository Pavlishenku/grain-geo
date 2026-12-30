#include "grain/geo/project.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string>

#include "grain/core.h"
#include "grain/geo/arc.h"
#include "grain/geo/dynamic_phase.h"
#include "grain/geo/excess_pressure.h"
#include "grain/geo/modal_phase.h"
#include "grain/geo/free_field.h"
#include "grain/geo/hydrodynamic_mass.h"
#include "grain/geo/fully_coupled.h"
#include "grain/geo/phase_equations.h"
#include "grain/geo/mesh_edges.h"
#include "grain/geo/initial_stress.h"
#include "grain/geo/mechanism.h"
#include "grain/geo/phase_solver.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/soil_validation.h"
#include "grain/geo/step_record.h"
#include "grain/geo/structure_model.h"
#include "grain/parallel.h"
#include "grain/geo/thermal_phase.h"
#include "grain/geo/updated_mesh.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

const Phase& construction_phase(const Project& p, const Phase& ph) {
  const Phase* out = &ph;
  while (keeps_construction(out->type)) out = &p.phases[static_cast<std::size_t>(out->parent)];
  return *out;
}

namespace {

constexpr int kMostSubspace = 20;

constexpr double kGeometryTolerance = 1e-9;
constexpr const char* kInterrupted = "calcul interrompu";

const SoilMaterial& material_of(const Project& p, const Phase& ph, int cluster) {
  return p.materials[static_cast<std::size_t>(ph.cluster_material[static_cast<std::size_t>(cluster)])];
}

void require_valid(bool ok, const std::string& msg) {
  if (!ok) throw Error("projet géotechnique : " + msg);
}

void validate_mesh(const Mesh& mesh) {
  require_valid(!mesh.elements.empty(), "maillage vide");
  require_valid(mesh.element_cluster.size() == mesh.elements.size(), "element_cluster n'a pas un terme par élément");
  const int nn = static_cast<int>(mesh.nodes.size());
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    require_valid(static_cast<int>(mesh.elements[e].size()) == node_count(mesh.element_type),
                  "élément " + std::to_string(e) + " : nombre de nœuds différent du type d'élément");
    for (int n : mesh.elements[e]) require_valid(n >= 0 && n < nn, "élément " + std::to_string(e) + " : nœud inexistant");
    const int c = mesh.element_cluster[e];
    require_valid(c >= 0 && c < mesh.cluster_count, "élément " + std::to_string(e) + " : cluster inexistant");
    const Point2& a = mesh.nodes[static_cast<std::size_t>(mesh.elements[e][0])];
    const Point2& b = mesh.nodes[static_cast<std::size_t>(mesh.elements[e][1])];
    const Point2& d = mesh.nodes[static_cast<std::size_t>(mesh.elements[e][2])];
    require_valid((b.x - a.x) * (d.y - a.y) - (d.x - a.x) * (b.y - a.y) > 0,
                  "élément " + std::to_string(e) + " : sommets non orientés dans le sens trigonométrique");
  }
}

bool same_points(const std::vector<Point2>& a, const std::vector<Point2>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                    [](const Point2& p, const Point2& q) { return p.x == q.x && p.y == q.y; });
}

bool same_loads(const std::vector<LineLoad>& a, const std::vector<LineLoad>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const LineLoad& p, const LineLoad& q) {
    return same_points({p.a, p.b}, {q.a, q.b}) && p.qx == q.qx && p.qy == q.qy && p.qx_b == q.qx_b &&
           p.qy_b == q.qy_b && p.frame == q.frame && p.qx_inc == q.qx_inc && p.qy_inc == q.qy_inc &&
           p.y_ref == q.y_ref && p.arc_angle == q.arc_angle;
  });
}

void validate_kept_construction(const Project& p, const Phase& ph, const std::string& who) {
  const Phase& parent = construction_phase(p, ph);
  const std::string keeps = who + keeping_subject(ph.type);
  require_valid(ph.cluster_active.empty() || ph.cluster_active == parent.cluster_active,
                keeps + "l'activation des clusters de sa phase parente");
  require_valid(ph.cluster_material.empty() || ph.cluster_material == parent.cluster_material,
                keeps + "les matériaux de sa phase parente");
  require_valid(ph.phreatic.points.empty() || same_points(ph.phreatic.points, parent.phreatic.points),
                keeps + "le niveau phréatique de sa phase parente");
  require_valid(ph.steady_pore_pressure.empty() || ph.steady_pore_pressure == parent.steady_pore_pressure,
                keeps + "les pressions interstitielles de sa phase parente");
  require_valid(ph.loads.empty() || same_loads(ph.loads, parent.loads),
                keeps + "les charges de sa phase parente");
}

void validate_safety_phase(const Project& p, const Phase& ph, const std::string& who) {
  const Phase& parent = construction_phase(p, ph);
  require_valid(ph.msf_increment > 0, who + " : incrément de Msf <= 0");
  validate_kept_construction(p, ph, who);
  require_valid(ph.cluster_unreduced.empty() || ph.cluster_unreduced.size() == static_cast<std::size_t>(p.mesh.cluster_count),
                who + " : cluster_unreduced n'a pas un terme par cluster");
  for (std::size_t c = 0; c < parent.cluster_material.size(); ++c) {
    const int mi = parent.cluster_material[c];
    if (c >= parent.cluster_active.size() || !parent.cluster_active[c] || mi < 0 ||
        static_cast<std::size_t>(mi) >= p.materials.size())
      continue;
    require_valid(p.materials[static_cast<std::size_t>(mi)].model != SoilMaterial::Model::ModifiedCamClay,
                  who + " : la réduction phi-c n'est pas programmée pour le Cam-Clay modifié (matériau " +
                      p.materials[static_cast<std::size_t>(mi)].name + ")");
    require_valid(p.materials[static_cast<std::size_t>(mi)].model != SoilMaterial::Model::SekiguchiOhta,
                  who + " : la réduction phi-c n'est pas programmée pour le Sekiguchi-Ohta (matériau " +
                      p.materials[static_cast<std::size_t>(mi)].name + ")");
    const SoilMaterial& soil = p.materials[static_cast<std::size_t>(mi)];
    require_valid(!is_barcelona(soil), who + " : la réduction phi-c n'est pas programmée pour le modèle de Barcelone (matériau " +
                                           soil.name + ")");
    require_valid(!is_casm(soil), who + " : la réduction phi-c n'est pas programmée pour le CASM (matériau " + soil.name + ")");
    require_valid(!is_user_defined(soil) || user_law(soil.user)->reduces_strength(),
                  who + " : la bibliothèque du matériau " + soil.name + " ne réduit pas ses résistances : pas de réduction phi-c");
    require_valid(!starts_from_stress_in_place(soil),
                  who + " : la réduction phi-c n'est pas programmée pour " + the_sand_law(soil) + " (matériau " + soil.name +
                      ") : lui donner un Mohr-Coulomb dans la phase précédente");
    require_valid(p.materials[static_cast<std::size_t>(mi)].model != SoilMaterial::Model::HoekBrown,
                  who + " : la réduction phi-c n'est pas programmée pour le Hoek-Brown (matériau " +
                      p.materials[static_cast<std::size_t>(mi)].name + ")");
  }
}

void validate_time_steps(double theta, const std::optional<double>& first, const std::optional<double>& max,
                         const std::string& who) {
  require_valid(theta >= 0.5 && theta <= 1, who + " : theta d'intégration en temps hors de [0,5, 1]");
  require_valid(first.value_or(1) > 0 && std::isfinite(first.value_or(1)), who + " : premier pas de temps <= 0");
  require_valid(max.value_or(1) > 0, who + " : pas de temps maximal <= 0");
}

bool validate_porous_materials(const Project& p, const Phase& ph, const std::string& who, bool unsaturated) {
  bool any = false;
  for (std::size_t k = 0; k < ph.cluster_active.size(); ++k) {
    if (!ph.cluster_active[k]) continue;
    const SoilMaterial& m = p.materials[static_cast<std::size_t>(ph.cluster_material[k])];
    if (!carries_pore_pressure(m)) continue;
    any = true;
    const std::string of = who + " : matériau " + m.name;
    require_valid(m.skempton_B || (m.nu_u > skeleton_poisson(m) && m.nu_u < 0.5),
                  of + " : coefficient de Poisson non drainé nu_u hors de ]nu, 0,5[ (raideur de l'eau de la consolidation)");
    if (!unsaturated) continue;
    require_valid(std::isfinite(m.porosity) && m.porosity > 0 && m.porosity < 1, of + " : porosité hors de ]0, 1[");
    try {
      validate(m.hydraulic);
    } catch (const Error& e) {
      require_valid(false, of + " : " + e.what());
    }
  }
  return any;
}

void validate_consolidation(const Project& p, const Phase& ph, const std::string& who) {
  const ConsolidationControl& c = ph.consolidation;
  require_valid(std::isfinite(c.time_interval) && c.time_interval >= 0, who + " : durée de consolidation négative ou non finie");
  require_valid(c.minimum_excess_pressure > 0 && std::isfinite(c.minimum_excess_pressure),
                who + " : surpression minimale d'arrêt <= 0");
  require_valid(c.degree > 0 && c.degree < 1, who + " : degré de consolidation d'arrêt hors de ]0, 1[");
  validate_time_steps(c.theta, c.first_time_step, c.max_time_step, who);
  validate_porous_materials(p, ph, who, false);
}

void validate_fully_coupled(const Project& p, const Phase& ph, const std::string& who) {
  const FlowDeformationControl& c = ph.flow_deformation;
  require_valid(std::isfinite(c.time_interval) && c.time_interval >= 0, who + " : durée de la phase négative ou non finie");
  validate_time_steps(c.theta, c.first_time_step, c.max_time_step, who);
  require_valid(validate_porous_materials(p, ph, who, true),
                who + " : couplage écoulement-déformation sans cluster poreux actif");
}

bool takes_imposed_strain(Phase::Type t) {
  return t != Phase::Type::K0Procedure && !keeps_construction(t) && t != Phase::Type::Dynamic;
}

void validate_contraction(const Project& p, const Phase& ph, const std::string& who) {
  if (ph.plate_contraction.empty()) return;
  require_valid(takes_imposed_strain(ph.type),
                who + " : pas de contraction de revêtement dans une phase K0, de sécurité, modale ou dynamique");
  require_valid(!p.axisymmetric, who + " : contraction de revêtement non programmée en axisymétrie");
  require_valid(ph.plate_contraction.size() == p.structures.plates.size(),
                who + " : plate_contraction n'a pas un terme par plaque");
  for (std::size_t i = 0; i < ph.plate_contraction.size(); ++i) {
    const double C = ph.plate_contraction[i];
    require_valid(std::isfinite(C) && std::fabs(C) < 1, who + " : contraction de revêtement hors de ]-1, 1[");
    require_valid(C == 0 || (i < ph.plate_active.size() && ph.plate_active[i]),
                  who + " : contraction donnée à une plaque inactive (plaque " + std::to_string(i) + ")");
  }
}

void validate_heating(const Project& p, const Phase& ph, const std::string& who) {
  require_valid(takes_imposed_strain(ph.type) || (ph.plate_heating.empty() && ph.anchor_heating.empty() && ph.embedded_heating.empty()),
                who + " : pas de changement de température des structures dans cette phase");
  validate_structure_heating(p, ph, who);
  require_valid(takes_imposed_strain(ph.type) || std::all_of(ph.cable_prestress.begin(), ph.cable_prestress.end(), [](double P0) { return P0 == 0; }),
                who + " : pas de précontrainte des câbles dans cette phase");
}

void validate_stage_target(const Project& p, const Phase& ph, const std::string& who) {
  const double target = ph.sum_m_stage;
  require_valid(std::isfinite(target) && target > 0 && target <= 1, who + " : ΣMstage visé hors de ]0, 1]");
  require_valid(target == 1 || ph.type == Phase::Type::Plastic, who + " : ΣMstage visé inférieur à 1 réservé aux phases plastiques");
  if (ph.parent < 0) return;
  require_valid(p.phases[static_cast<std::size_t>(ph.parent)].sum_m_stage == 1 ||
                    !(ends_branch(ph.type) || ph.type == Phase::Type::Dynamic),
                who + " : la phase parente s'arrête à ΣMstage < 1, ses forces ne sont pas en équilibre ; la faire suivre d'une "
                      "phase plastique avant une sécurité, une dynamique ou une analyse modale");
}

void validate_suctions(const Project& p, const Phase& ph, const std::string& who) {
  if (ph.cluster_suction.empty()) return;
  require_valid(ph.cluster_suction.size() == static_cast<std::size_t>(p.mesh.cluster_count),
                who + " : cluster_suction n'a pas un terme par cluster");
  require_valid(!keeps_construction(ph.type) && ph.type != Phase::Type::Dynamic && ph.type != Phase::Type::FullyCoupled,
                who + " : une succion imposée demande une phase initiale, plastique ou de consolidation");
  for (std::size_t c = 0; c < ph.cluster_suction.size(); ++c) {
    if (!ph.cluster_suction[c]) continue;
    require_valid(std::isfinite(*ph.cluster_suction[c]) && *ph.cluster_suction[c] >= 0,
                  who + " : succion négative ou non finie (cluster " + std::to_string(c) + ")");
    const int m = c < ph.cluster_material.size() ? ph.cluster_material[c] : -1;
    require_valid(m >= 0 && static_cast<std::size_t>(m) < p.materials.size() && is_barcelona(p.materials[static_cast<std::size_t>(m)]),
                  who + " : la succion imposée ne s'applique qu'au modèle de Barcelone (cluster " + std::to_string(c) + ")");
  }
}

void validate_clusters_in_place(const Project& p, const Phase& ph, const std::string& who) {
  if (ph.type == Phase::Type::K0Procedure || keeps_construction(ph.type)) return;
  const Phase* parent = ph.parent >= 0 ? &construction_phase(p, p.phases[static_cast<std::size_t>(ph.parent)]) : nullptr;
  for (std::size_t c = 0; c < std::min(ph.cluster_active.size(), ph.cluster_material.size()); ++c) {
    const int m = ph.cluster_material[c];
    if (!ph.cluster_active[c] || m < 0 || static_cast<std::size_t>(m) >= p.materials.size()) continue;
    const SoilMaterial& soil = p.materials[static_cast<std::size_t>(m)];
    if (!starts_from_stress_in_place(soil) && !is_casm(soil)) continue;
    const std::string law = is_casm(soil) ? "CASM" : sand_law_name(soil);
    require_valid(!p.axisymmetric || !plane_strain_only(soil),
                  who + " : " + the_sand_law(soil) + " est formulé en déformations planes, pas en axisymétrie (matériau " + soil.name + ")");
    require_valid(parent && c < parent->cluster_active.size() && parent->cluster_active[c],
                  who + " : un sol " + law + " ne se met pas en place par un chargement gravitaire ni par une phase de "
                        "construction : le placer avec une autre loi ou une procédure K0, puis lui donner le matériau " + soil.name);
  }
}

bool on_moved_mesh(const Project& p, const Phase& ph) {
  const Phase* a = &ph;
  for (; !a->updated_mesh && a->parent >= 0; a = &p.phases[static_cast<std::size_t>(a->parent)]) {}
  return a->updated_mesh;
}

void validate_updated_mesh(const Project& p, const Phase& ph, const std::string& who) {
  require_valid(!ph.updated_mesh || ph.type == Phase::Type::Plastic, who + " : le maillage actualisé est réservé aux phases plastiques");
  require_valid(!ph.updated_water || (on_moved_mesh(p, ph) && ph.steady_pore_pressure.empty()),
                who + " : les pressions actualisées demandent un maillage actualisé et un niveau phréatique");
  if (!on_moved_mesh(p, ph)) return;
  require_valid(ph.type == Phase::Type::Plastic || ph.type == Phase::Type::Safety,
                who + " : seules des phases plastiques et de sécurité suivent une phase à maillage actualisé");
  require_valid(!has_temperatures(p, static_cast<std::size_t>(&ph - p.phases.data())),
                who + " : le maillage actualisé n'est pas programmé avec des températures");
  const Phase& construction = construction_phase(p, ph);
  require_valid(std::none_of(construction.embedded_active.begin(), construction.embedded_active.end(), [](bool on) { return on; }),
                who + " : le maillage actualisé n'est pas programmé avec des pieux ancrés (embedded beams)");
  for (std::size_t c = 0; c < std::min(construction.cluster_active.size(), construction.cluster_material.size()); ++c) {
    const int m = construction.cluster_material[c];
    if (!construction.cluster_active[c] || m < 0 || static_cast<std::size_t>(m) >= p.materials.size()) continue;
    const SoilMaterial& soil = p.materials[static_cast<std::size_t>(m)];
    require_valid(follows_updated_mesh(soil), who + " : le maillage actualisé n'est pas programmé pour la loi du matériau « " +
                                                  soil.name + " » (direction propre qui tournerait avec le sol)");
  }
}

void validate_phase(const Project& p, std::size_t i) {
  const Phase& ph = p.phases[i];
  const std::string who = "phase " + std::to_string(i) + " (" + ph.name + ")";
  const auto clusters = static_cast<std::size_t>(p.mesh.cluster_count);
  if (i == 0) {
    require_valid(ph.type == Phase::Type::K0Procedure || ph.type == Phase::Type::GravityLoading,
                  who + " : la phase initiale est une procédure K0 ou un chargement gravitaire");
    require_valid(ph.parent == -1, who + " : la phase initiale n'a pas de parent");
    require_valid(ph.type != Phase::Type::K0Procedure || ph.loads.empty(), who + " : la procédure K0 ne prend pas de charge");
  } else {
    require_valid(ph.type == Phase::Type::Plastic || ph.type == Phase::Type::Safety ||
                      ph.type == Phase::Type::Consolidation || ph.type == Phase::Type::FullyCoupled ||
                      ph.type == Phase::Type::Dynamic || ph.type == Phase::Type::Modal || ph.type == Phase::Type::Thermal,
                  who + " : seule la phase initiale est K0 ou gravitaire");
    require_valid(ph.parent >= 0 && static_cast<std::size_t>(ph.parent) < i, who + " : parent inexistant ou postérieur");
    require_valid(p.phases[static_cast<std::size_t>(ph.parent)].type != Phase::Type::Safety,
                  who + " : une phase ne peut pas suivre une phase de sécurité");
    require_valid(p.phases[static_cast<std::size_t>(ph.parent)].type != Phase::Type::Modal,
                  who + " : une phase ne suit pas une analyse modale, qui ne change rien : lui donner la même phase parente");
  }
  require_valid(ph.cluster_volumetric_strain.empty() ||
                    takes_imposed_strain(ph.type),
                who + " : déformation volumique imposée réservée aux phases plastiques et au chargement gravitaire");
  require_valid(ph.cluster_volumetric_strain.empty() || ph.cluster_volumetric_strain.size() == clusters,
                who + " : cluster_volumetric_strain n'a pas un terme par cluster");
  require_valid(std::isfinite(ph.time_interval) && ph.time_interval >= 0, who + " : durée de la phase négative ou non finie");
  if (ph.type == Phase::Type::GravityLoading)
    for (std::size_t c = 0; c < std::min({clusters, ph.cluster_active.size(), ph.cluster_material.size()}); ++c) {
      const int m = ph.cluster_material[c];
      if (!ph.cluster_active[c] || m < 0 || static_cast<std::size_t>(m) >= p.materials.size()) continue;
      const SoilMaterial& soil = p.materials[static_cast<std::size_t>(m)];
      require_valid(!is_creeping(soil),
                    who + " : un sol qui flue (Soft Soil Creep, Sekiguchi-Ohta visqueux) part d'une procédure K0 "
                          "(préconsolidation par OCR ou POP), pas d'un chargement gravitaire");
      require_valid(!soil.shansep, who + " : une résistance SHANSEP part d'une procédure K0 (préconsolidation par OCR ou "
                                         "POP), pas d'un chargement gravitaire");
    }
  require_valid(ph.time_interval == 0 || ph.type == Phase::Type::Plastic,
                who + " : time_interval est réservé aux phases plastiques (la consolidation et le couplage ont leur durée)");
  validate_suctions(p, ph, who);
  for (double e : ph.cluster_volumetric_strain)
    require_valid(std::isfinite(e) && e > -1, who + " : déformation volumique imposée non finie ou <= -1");
  validate_clusters_in_place(p, ph, who);
  validate_contraction(p, ph, who);
  validate_heating(p, ph, who);
  validate_stage_target(p, ph, who);
  validate_updated_mesh(p, ph, who);
  const PhaseControl& c = ph.control;
  require_valid(c.max_steps.value_or(1) > 0 && c.max_iterations.value_or(1) > 0,
                who + " : nombres d'étapes et d'itérations de la phase > 0");
  require_valid(c.tolerance.value_or(1) > 0 && std::isfinite(c.tolerance.value_or(1)), who + " : tolérance de la phase <= 0");
  require_valid(c.first_step.value_or(1) > 0 && c.first_step.value_or(1) <= 1, who + " : premier pas de la phase hors de ]0, 1]");
  using Stiffness = PhaseControl::Stiffness;
  const bool plastic = ph.type == Phase::Type::Plastic;
  require_valid(c.stiffness == Stiffness::Newton || plastic || ph.type == Phase::Type::Safety,
                who + " : matrice des itérations choisie pour les seules phases plastiques et de sécurité");
  require_valid(c.subspace >= 0 && c.subspace <= kMostSubspace, who + " : dimension du sous-espace de l'accélérateur hors de [0, 20]");
  require_valid(c.over_relaxation >= 1 && c.over_relaxation < 2, who + " : facteur de surrelaxation hors de [1, 2[");
  require_valid(c.over_relaxation == 1 || (c.stiffness == Stiffness::Elastic && c.subspace == 0),
                who + " : surrelaxation réservée à la matrice élastique sans accélérateur");
  require_valid(!c.graded_tolerance || plastic, who + " : tolérance graduelle réservée aux phases plastiques");
  if (!ph.steady_pore_pressure.empty()) {
    require_valid(ph.steady_pore_pressure.size() == p.mesh.nodes.size(),
                  who + " : steady_pore_pressure n'a pas un terme par nœud du maillage");
    for (double v : ph.steady_pore_pressure)
      require_valid(std::isfinite(v), who + " : pression interstitielle nodale non finie");
    require_valid(ph.phreatic.points.empty(),
                  who + " : niveau phréatique et champ de pressions interstitielles exclusifs (11.2)");
  }
  validate_added_masses(p, ph, who);
  if (ph.type == Phase::Type::Safety) {
    validate_safety_phase(p, ph, who);
    return;
  }
  if (ph.type == Phase::Type::Thermal) {
    validate_kept_construction(p, ph, who);
    return;
  }
  if (ph.type == Phase::Type::Modal) {
    validate_modal_phase(p, ph, who);
    validate_kept_construction(p, ph, who);
    return;
  }
  require_valid(ph.cluster_active.size() == clusters, who + " : cluster_active n'a pas un terme par cluster");
  require_valid(ph.cluster_material.size() == clusters, who + " : cluster_material n'a pas un terme par cluster");
  bool any = false;
  for (std::size_t c = 0; c < clusters; ++c) {
    if (!ph.cluster_active[c]) continue;
    any = true;
    const int m = ph.cluster_material[c];
    require_valid(m >= 0 && static_cast<std::size_t>(m) < p.materials.size(),
                  who + " : cluster " + std::to_string(c) + " actif sans matériau valide");
  }
  require_valid(any, who + " : aucun cluster actif");
  if (ph.type == Phase::Type::Consolidation) validate_consolidation(p, ph, who);
  if (ph.type == Phase::Type::FullyCoupled) validate_fully_coupled(p, ph, who);
  if (ph.type == Phase::Type::Dynamic) validate_dynamic_phase(p, ph, who);
  if (ph.type == Phase::Type::Dynamic && ph.dynamics.consolidation) {
    validate_time_steps(ph.dynamics.consolidation->theta, std::nullopt, std::nullopt, who);
    require_valid(validate_porous_materials(p, ph, who, false), who + " : dynamique avec consolidation sans cluster poreux actif");
  }
  const auto& pts = ph.phreatic.points;
  for (std::size_t k = 1; k < pts.size(); ++k)
    require_valid(pts[k].x > pts[k - 1].x, who + " : niveau phréatique à abscisses non strictement croissantes");
}

void validate(const Project& p, const StructureMesh& sm) {
  require_valid(!p.phases.empty(), "aucune phase");
  require_valid(p.gamma_w > 0, "poids volumique de l'eau <= 0");
  for (std::size_t i = 0; i < p.materials.size(); ++i) {
    const std::string at = "projet géotechnique : matériau " + std::to_string(i) + " (" + p.materials[i].name + ")";
    validate_soil_material(p.materials[i], at);
    require_user_library(p.materials[i], at);
  }
  validate_mesh(p.mesh);
  for (const auto* points : {&p.tracked.nodes, &p.tracked.stress_points})
    for (const Point2& x : *points) require_valid(std::isfinite(x.x) && std::isfinite(x.y), "points suivis : coordonnées non finies");
  if (p.axisymmetric) {
    for (const Point2& q : p.mesh.nodes) require_valid(q.x >= 0, "axisymétrie : nœud de rayon négatif (x < 0)");
    const Structures& s = p.structures;
    require_valid(s.geogrids.empty() && s.interfaces.empty() && s.anchors.empty() && s.embedded_beams.empty(),
                  "axisymétrie : les géogrilles, interfaces, ancrages et pieux ancrés ne sont pas programmés");
    validate_axisymmetric_plates(p);
  }
  validate_structures(p, sm);
  for (std::size_t i = 0; i < p.phases.size(); ++i) {
    validate_phase(p, i);
    validate_phase_structures(p, sm, i);
    validate_thermal_phase(p, i);
  }
}

void require_options(const RunOptions& opt) {
  require_valid(opt.max_steps > 0 && opt.max_iterations > 0, "options : nombres d'étapes et d'itérations > 0");
  require_valid(opt.tolerance > 0, "options : tolérance <= 0");
  require_valid(opt.first_step > 0 && opt.first_step <= 1, "options : premier pas hors de ]0, 1]");
  require_valid(opt.safety_window >= 1, "options : fenêtre d'arrêt du calcul de sécurité < 1");
  require_valid(opt.safety_tolerance > 0, "options : tolérance d'arrêt du calcul de sécurité <= 0");
  require_valid(opt.threads >= 0, "options : nombre de fils de calcul < 0");
  require_valid(opt.kept_steps >= 0, "options : nombre d'étapes gardées par phase < 0");
}

ElementGeometry element_geometry(const Mesh& mesh, std::size_t e, bool axisymmetric) {
  std::vector<Point2> x;
  for (int n : mesh.elements[e]) x.push_back(mesh.nodes[static_cast<std::size_t>(n)]);
  return triangle_geometry(triangle_element(mesh.element_type), x, axisymmetric);
}

int dof(int node, int k) { return node_dof(node, k); }

void add_edge_traction(const Project& p, const Edge& ed, const EdgeTraction& traction, Eigen::VectorXd& f) {
  const Mesh& mesh = p.mesh;
  std::vector<Point2> nodes;
  for (int n : ed.nodes) nodes.push_back(mesh.nodes[static_cast<std::size_t>(n)]);
  const std::vector<std::array<double, 2>> fe =
      edge_forces(triangle_element(mesh.element_type), nodes, traction, p.axisymmetric);
  for (std::size_t j = 0; j < ed.nodes.size(); ++j)
    for (int k = 0; k < 2; ++k) f(dof(ed.nodes[j], k)) += fe[j][static_cast<std::size_t>(k)];
}

std::set<std::pair<int, int>> interface_faces(const Project& p, const Phase& ph) {
  std::set<std::pair<int, int>> out;
  const auto& interfaces = p.structures.interfaces;
  for (std::size_t i = 0; i < interfaces.size(); ++i) {
    if (i >= ph.interface_active.size() || !ph.interface_active[i]) continue;
    for (const Mesh::LineEdge& le : p.mesh.line_edges) {
      if (le.line != interfaces[i].line) continue;
      for (const std::vector<int>* face : {&le.left, &le.right})
        out.insert(std::minmax(face->front(), face->back()));
    }
  }
  return out;
}

void add_boundary_water(const Project& p, const Phase& ph, const PoreWater& water, const std::vector<bool>& active,
                        Eigen::VectorXd& f) {
  if (water.dry()) return;
  const std::set<std::pair<int, int>> covered = interface_faces(p, ph);
  for (const auto& [ed, count] : active_edges(p.mesh, active)) {
    if (count != 1 || covered.count(std::minmax(ed.a(), ed.b())) > 0) continue;
    add_edge_traction(p, ed,
                      [&](const Point2& x, const Point2& t) {
                        const double pw = water.pressure(x);
                        return std::array<double, 2>{-pw * t.y, pw * t.x};
                      },
                      f);
  }
}

std::array<double, 2> line_load_traction(const LineLoad& load, const LineSupport& support, const Point2& x) {
  const double s = support.parameter(x);
  const double depth = load.y_ref - x.y;
  const double q1 = load.qx + s * (load.qx_b.value_or(load.qx) - load.qx) + load.qx_inc * depth;
  const double q2 = load.qy + s * (load.qy_b.value_or(load.qy) - load.qy) + load.qy_inc * depth;
  if (load.frame == LineLoad::Frame::Global) return {q1, q2};
  const Point2 t = support.tangent(x);
  return {q1 * t.x - q2 * t.y, q1 * t.y + q2 * t.x};
}

void add_moved_boundary_water(const Project& p, const Phase& ph, const PoreWater& water, const PhaseSetup& s, bool updated,
                              Eigen::VectorXd& f) {
  if (water.dry()) return;
  const Mesh& mesh = p.mesh;
  const std::set<std::pair<int, int>> covered = interface_faces(p, ph);
  const auto of = [](const std::vector<Point2>& x, const std::vector<int>& nodes) {
    std::vector<Point2> out;
    for (int n : nodes) out.push_back(x[static_cast<std::size_t>(n)]);
    return out;
  };
  for (const auto& [ed, count] : active_edges(mesh, s.active)) {
    if (count != 1 || covered.count(std::minmax(ed.a(), ed.b())) > 0) continue;
    const std::vector<Point2> now = of(s.position, ed.nodes), read = updated ? now : of(mesh.nodes, ed.nodes);
    const MaterialEdgeTraction traction = [&](const ShapeVector& N, const Point2& t) {
      const double pw = water.pressure(edge_point(read, N));
      return std::array<double, 2>{-pw * t.y, pw * t.x};
    };
    const std::vector<std::array<double, 2>> fe = edge_forces(triangle_element(mesh.element_type), now, traction, p.axisymmetric);
    for (std::size_t j = 0; j < ed.nodes.size(); ++j)
      for (int k = 0; k < 2; ++k) f(dof(ed.nodes[j], k)) += fe[j][static_cast<std::size_t>(k)];
  }
}

void add_line_loads(const Project& p, const std::vector<LineLoad>& loads, const PhaseSetup& s, double tol,
                    Eigen::VectorXd& f) {
  if (loads.empty()) return;
  const std::vector<Edge> edges = load_edges(p.mesh, s.active, s.node_active);
  for (const LineLoad& load : loads) {
    require_valid(std::hypot(load.b.x - load.a.x, load.b.y - load.a.y) > tol, "charge linéique de longueur nulle");
    require_valid(std::isfinite(load.qx_inc) && std::isfinite(load.qy_inc) && std::isfinite(load.y_ref),
                  "charge linéique : gradient vertical ou cote de référence non fini");
    require_valid(std::isfinite(load.arc_angle), "charge linéique : angle d'arc non fini");
    const LineSupport support(load.a, load.b, load.arc_angle, "charge linéique");
    bool carried = false;
    for (const Edge& ed : edges) {
      if (!support.contains(p.mesh, ed, tol)) continue;
      carried = true;
      add_edge_traction(p, ed, [&](const Point2& x, const Point2&) { return line_load_traction(load, support, x); }, f);
    }
    require_valid(carried, "charge linéique : aucune arête d'un sol ou d'une structure actifs sur son segment");
  }
}

double model_extent(const Mesh& mesh) {
  double xmin = mesh.nodes[0].x, xmax = xmin, ymin = mesh.nodes[0].y, ymax = ymin;
  for (const Point2& q : mesh.nodes) {
    xmin = std::min(xmin, q.x), xmax = std::max(xmax, q.x);
    ymin = std::min(ymin, q.y), ymax = std::max(ymax, q.y);
  }
  return std::max(xmax - xmin, ymax - ymin);
}

std::vector<bool> supported_dofs(const Mesh& mesh, const BoundaryConditions& bc, double tol, std::size_t ndof) {
  using Fixity = BoundaryConditions::Fixity;
  double xmin = mesh.nodes[0].x, xmax = xmin, ymin = mesh.nodes[0].y, ymax = ymin;
  for (const Point2& q : mesh.nodes) {
    xmin = std::min(xmin, q.x), xmax = std::max(xmax, q.x);
    ymin = std::min(ymin, q.y), ymax = std::max(ymax, q.y);
  }
  std::vector<bool> fixed(ndof, false);
  auto support = [&fixed](int node, Fixity f, int normal) {
    if (f == Fixity::Free) return;
    fixed[static_cast<std::size_t>(dof(node, normal))] = true;
    if (f == Fixity::Full) fixed[static_cast<std::size_t>(dof(node, 1 - normal))] = true;
  };
  for (std::size_t n = 0; n < mesh.nodes.size(); ++n) {
    const Point2& q = mesh.nodes[n];
    const int i = static_cast<int>(n);
    if (std::fabs(q.x - xmin) <= tol) support(i, bc.x_min, 0);
    if (std::fabs(q.x - xmax) <= tol) support(i, bc.x_max, 0);
    if (std::fabs(q.y - ymin) <= tol) support(i, bc.y_min, 1);
    if (std::fabs(q.y - ymax) <= tol) support(i, bc.y_max, 1);
  }
  return fixed;
}

class DofGroups {
 public:
  explicit DofGroups(std::size_t n) : parent_(n) {
    for (std::size_t i = 0; i < n; ++i) parent_[i] = static_cast<int>(i);
  }
  int root(int d) {
    while (parent_[static_cast<std::size_t>(d)] != d) d = parent_[static_cast<std::size_t>(d)] = parent_[static_cast<std::size_t>(parent_[static_cast<std::size_t>(d)])];
    return d;
  }
  void join(int a, int b) { parent_[static_cast<std::size_t>(root(a))] = root(b); }

 private:
  std::vector<int> parent_;
};

std::map<int, double> prescribed_components(const Project& p, const Phase& ph, const StructureMesh& sm) {
  std::map<int, double> out;
  for (const PrescribedDisplacement& d : ph.prescribed_displacements)
    for (int e : sm.edges_of_line[static_cast<std::size_t>(d.line)])
      for (int n : p.mesh.line_edges[static_cast<std::size_t>(e)].nodes) {
        if (d.ux) out[dof(n, 0)] = *d.ux;
        if (d.uy) out[dof(n, 1)] = *d.uy;
        if (d.rotation) out[dof(n, 2)] = *d.rotation;
      }
  return out;
}

std::map<int, std::size_t> moved_components(const Project& p, const Phase& ph, const StructureMesh& sm) {
  std::map<int, std::size_t> out;
  if (ph.type != Phase::Type::Dynamic) return out;
  const auto& motions = ph.dynamics.line_motions;
  for (std::size_t m = 0; m < motions.size(); ++m)
    for (int e : sm.edges_of_line[static_cast<std::size_t>(motions[m].line)])
      for (int n : p.mesh.line_edges[static_cast<std::size_t>(e)].nodes) {
        if (motions[m].direction.x != 0) out[dof(n, 0)] = m;
        if (motions[m].direction.y != 0) out[dof(n, 1)] = m;
      }
  return out;
}

void support_axis_rotations(const Mesh& mesh, double tol, std::vector<bool>& fixed) {
  for (std::size_t n = 0; n < mesh.nodes.size(); ++n)
    if (std::fabs(mesh.nodes[n].x) <= tol) fixed[static_cast<std::size_t>(dof(static_cast<int>(n), 2))] = true;
}

void number_equations(const Project& p, const Phase& phase, const Phase& ph, const StructureMesh& sm, double tol, PhaseSetup& s) {
  const Mesh& mesh = p.mesh;
  const std::size_t ndof = dof_count(p, sm);
  std::vector<bool> in_system(ndof, false);
  for (std::size_t n = 0; n < mesh.nodes.size(); ++n) {
    const int i = static_cast<int>(n);
    if (s.node_active[n]) in_system[static_cast<std::size_t>(dof(i, 0))] = in_system[static_cast<std::size_t>(dof(i, 1))] = true;
    if (s.structures.rotation_free[n]) in_system[static_cast<std::size_t>(dof(i, 2))] = true;
  }
  for (const HingeElement& h : s.structures.hinges) in_system[static_cast<std::size_t>(h.dofs[0])] = true;
  for (int d : s.structures.embedded_dofs) in_system[static_cast<std::size_t>(d)] = true;
  std::vector<bool> supported = supported_dofs(mesh, phase_fixities(p, phase), tol, ndof);
  if (p.axisymmetric) support_axis_rotations(mesh, tol, supported);
  std::map<int, double> prescribed = prescribed_components(p, ph, sm);
  const std::map<int, std::size_t> moved = moved_components(p, phase, sm);
  DofGroups groups(ndof);
  if (sides_tied(phase))
    for (const auto& [a, b] : tied_side_nodes(mesh, s.node_active, tol))
      for (int k = 0; k < 2; ++k) groups.join(dof(a, k), dof(b, k));
  for (const auto& [a, b] : s.structures.ties)
    for (int k = 0; k < 2; ++k) groups.join(dof(a, k), dof(b, k));
  for (const auto& [a, b] : s.structures.dof_ties) groups.join(a, b);
  std::map<int, std::vector<int>> members;
  for (std::size_t d = 0; d < ndof; ++d) members[groups.root(static_cast<int>(d))].push_back(static_cast<int>(d));
  s.equation.assign(ndof, -1);
  for (const auto& [root, dofs] : members) {
    bool active = false, fixed = false;
    const int* source = nullptr;
    const std::size_t* motion = nullptr;
    int moved_dof = -1;
    for (const int& d : dofs) {
      if (const auto it = moved.find(d); !motion && it != moved.end()) motion = &it->second, moved_dof = d;
      active = active || in_system[static_cast<std::size_t>(d)];
      fixed = fixed || supported[static_cast<std::size_t>(d)];
      if (!source && in_system[static_cast<std::size_t>(d)] && prescribed.count(d)) source = &d;
    }
    if (!active) continue;
    if (motion) {
      const Point2& direction = phase.dynamics.line_motions[*motion].direction;
      s.line_moved.push_back({dofs, moved_dof % kNodeDofs == 0 ? direction.x : direction.y, *motion});
    } else if (source) {
      s.prescribed_groups.push_back({*source, prescribed.at(*source), dofs});
    } else if (!fixed) {
      const int eq = s.free_count++;
      for (int d : dofs) s.equation[static_cast<std::size_t>(d)] = eq;
    }
  }
}

void add_point_loads(const Project& p, const std::vector<PointLoad>& loads, Eigen::VectorXd& f) {
  for (const PointLoad& load : loads) {
    const int n = p.mesh.point_nodes[static_cast<std::size_t>(load.point)];
    f(dof(n, 0)) += load.Fx;
    f(dof(n, 1)) += load.Fy;
  }
}

Point2 plate_lower_end(const Project& p, const StructureMesh& sm, const Plate& plate) {
  const auto& edges = sm.edges_of_line[static_cast<std::size_t>(plate.line)];
  const Point2& a = p.mesh.nodes[static_cast<std::size_t>(p.mesh.line_edges[static_cast<std::size_t>(edges.front())].nodes.front())];
  const Point2& b = p.mesh.nodes[static_cast<std::size_t>(p.mesh.line_edges[static_cast<std::size_t>(edges.back())].nodes.back())];
  return a.y < b.y ? a : b;
}

std::vector<std::vector<bool>> elastic_points(const Project& p, const Phase& phase, const StructureMesh& sm,
                                               const std::vector<ElementGeometry>& geometry,
                                               const std::vector<bool>& active, double tol) {
  std::vector<std::vector<bool>> out(geometry.size());
  const Structures& s = p.structures;
  const auto keep_elastic = [&](const Point2& centre, double radius, double top) {
    for (std::size_t e = 0; e < geometry.size(); ++e) {
      if (!active[e]) continue;
      for (std::size_t g = 0; g < geometry[e].size(); ++g) {
        const Point2& x = geometry[e][g].x;
        if (x.y > top || std::hypot(x.x - centre.x, x.y - centre.y) > radius) continue;
        out[e].resize(geometry[e].size(), false);
        out[e][g] = true;
      }
    }
  };
  for (std::size_t i = 0; i < s.plates.size(); ++i) {
    const Plate& plate = s.plates[i];
    if (!plate.prevent_punching || i >= phase.plate_active.size() || !phase.plate_active[i]) continue;
    const PlateMaterial& m = s.plate_materials[static_cast<std::size_t>(plate.material)];
    const Point2 end = plate_lower_end(p, sm, plate);
    keep_elastic(end, std::sqrt(12 * m.EI / m.EA), end.y + tol);
  }
  for (std::size_t i = 0; i < s.embedded_beams.size() && i < phase.embedded_active.size(); ++i) {
    const EmbeddedBeamMaterial& m = s.embedded_materials[static_cast<std::size_t>(s.embedded_beams[i].material)];
    if (phase.embedded_active[i] && m.behaviour == EmbeddedBeamMaterial::Behaviour::Pile)
      keep_elastic(s.embedded_beams[i].foot, m.D / 2, std::numeric_limits<double>::infinity());
  }
  return out;
}

void set_fully_coupled(const Project& p, const Phase& phase, const std::vector<ElementGeometry>& geometry, double tol,
                       PhaseSetup& s) {
  static const std::set<std::pair<int, int>> kNoFaces;
  static const ConsolidationControl kNoDrainage;
  const PressureFieldInput in{p.mesh, geometry, s.active, s.material, kNoFaces, s.structures.ties, kNoDrainage, p.gamma_w, tol};
  s.pressure = pressure_field(in);
  free_all_nodes(s.pressure);
  const FlowDeformationControl& c = phase.flow_deformation;
  try {
    s.flow.emplace(coupled_flow_system(s.pressure, in, p.axisymmetric, c.conditions));
    if (c.reference_flow) s.p_steady = reference_flow_pressure(p, phase, geometry, s.active, s.material, s.structures.ties);
  } catch (const Error& e) {
    require_valid(false, "phase (" + phase.name + ") : " + e.what());
  }
}

std::shared_ptr<DynamicSetup> dynamic_setup(const Project& p, const Phase& ph, const PhaseSetup& s, double tol) {
  using Fixity = BoundaryConditions::Fixity;
  const DynamicControl& c = ph.dynamics;
  const auto out = std::make_shared<DynamicSetup>(p, ph);
  DynamicSetup& d = *out;
  set_boundary_edges(p.mesh, s.active, tol, d);
  for (const LineMotion& m : c.line_motions) d.motions.emplace_back(m.motion);
  d.moved = s.line_moved;
  d.base_fixity = p.boundary.y_min;
  if (c.boundaries.base == DynamicBoundaries::Base::Rigid) {
    const auto move_base = [&](const std::optional<ImposedMotion>& motion, int k) {
      if (!motion || p.boundary.y_min == Fixity::Free) return;
      DynamicSetup::Moved g;
      double y_min = p.mesh.nodes[0].y;
      for (const Point2& q : p.mesh.nodes) y_min = std::min(y_min, q.y);
      for (std::size_t n = 0; n < p.mesh.nodes.size(); ++n)
        if (s.node_active[n] && std::fabs(p.mesh.nodes[n].y - y_min) <= tol) g.dofs.push_back(dof(static_cast<int>(n), k));
      g.motion = d.motions.size();
      d.motions.emplace_back(*motion);
      d.moved.push_back(std::move(g));
    };
    move_base(c.boundaries.base_x, 0);
    move_base(c.boundaries.base_y, 1);
  }
  const auto add = [&](const DynamicSignal& signal, Eigen::VectorXd f) { d.loads.emplace_back(signal, std::move(f)); };
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(s.f_target.size());
  for (const auto& l : c.line_loads) {
    Eigen::VectorXd f = zero;
    add_line_loads(p, {l.load}, s, tol, f);
    add(l.signal, std::move(f));
  }
  for (const auto& l : c.point_loads) {
    Eigen::VectorXd f = zero;
    add_point_loads(p, {l.load}, f);
    add(l.signal, std::move(f));
  }
  return out;
}

PointWeights suction_targets(const Project& p, const Phase& phase, const std::vector<ElementGeometry>& geometry,
                             const PoreWater& water, const PhaseSetup& s) {
  PointWeights out;
  if (keeps_construction(phase.type) || phase.type == Phase::Type::Dynamic) return out;
  for (std::size_t e = 0; e < s.active.size(); ++e) {
    if (!s.active[e] || !is_barcelona(*s.material[e])) continue;
    out.resize(s.active.size());
    const auto c = static_cast<std::size_t>(p.mesh.element_cluster[e]);
    const std::optional<double> given = phase.cluster_suction.empty() ? std::nullopt : phase.cluster_suction[c];
    for (std::size_t q = 0; q < geometry[e].size(); ++q) {
      const StressPointGeometry& g = geometry[e][q];
      out[e].push_back(s.p_steady[e][q] > 0 ? 0.0 : given.value_or(water.suction_at(static_cast<int>(e), g.N, g.x)));
    }
  }
  return out;
}

PointWeights suctions_before(const Project& p, const Phase& phase, const std::vector<ElementGeometry>& geometry, const PhaseSetup& s) {
  PointWeights out;
  if (phase.type != Phase::Type::FullyCoupled || s.suction.empty()) return out;
  const PoreWater water(p, construction_phase(p, p.phases[static_cast<std::size_t>(phase.parent)]));
  out.resize(s.active.size());
  for (std::size_t e = 0; e < s.active.size(); ++e)
    for (const StressPointGeometry& g : geometry[e]) out[e].push_back(water.suction_at(static_cast<int>(e), g.N, g.x));
  return out;
}

void set_suction_in_place(const PhaseSetup& s, State& state) {
  for (std::size_t e = 0; e < s.suction.size(); ++e)
    for (std::size_t q = 0; q < s.suction[e].size(); ++q)
      if (UnsaturatedState& u = state.points[e][q].barcelona; !u.started) u.suction = {s.suction[e][q], 0, 0};
}

int flooded_points(const PhaseSetup& s, const State& state) {
  int count = 0;
  for (std::size_t e = 0; e < s.suction.size(); ++e)
    for (std::size_t q = 0; q < s.suction[e].size(); ++q)
      if (wetting_overshoot(state.points[e][q], s.p_steady[e][q]) > 1) ++count;
  return count;
}

PhaseSetup phase_setup(const Project& p, const Phase& phase, const std::vector<ElementGeometry>& geometry,
                       const StructureMesh& sm) {
  const Mesh& mesh = p.mesh;
  const Phase& ph = construction_phase(p, phase);
  const PoreWater water(p, ph);
  const std::size_t ne = mesh.elements.size();
  PhaseSetup s;
  s.model_size = model_extent(mesh);
  const double tol = kGeometryTolerance * s.model_size;
  s.active.resize(ne);
  s.material.assign(ne, nullptr);
  s.reduced.assign(ne, false);
  s.p_steady.resize(ne);
  s.node_active.assign(mesh.nodes.size(), false);
  for (std::size_t e = 0; e < ne; ++e) {
    const auto c = static_cast<std::size_t>(mesh.element_cluster[e]);
    s.active[e] = ph.cluster_active[c];
    if (s.active[e]) {
      s.material[e] = &material_of(p, ph, static_cast<int>(c));
      s.reduced[e] = phase.cluster_unreduced.empty() || !phase.cluster_unreduced[c];
      for (int n : mesh.elements[e]) s.node_active[static_cast<std::size_t>(n)] = true;
    }
    const bool carries = s.active[e] && carries_pore_pressure(*s.material[e]);
    for (const StressPointGeometry& g : geometry[e])
      s.p_steady[e].push_back(carries ? water.pressure_at(static_cast<int>(e), g.N, g.x) : 0.0);
  }
  s.free_strain.resize(ne);
  if (!phase.cluster_volumetric_strain.empty())
    for (std::size_t e = 0; e < ne; ++e) {
      const double imposed = phase.cluster_volumetric_strain[static_cast<std::size_t>(mesh.element_cluster[e])] / 3;
      if (s.active[e] && imposed != 0) s.free_strain[e].assign(geometry[e].size(), Strain4(imposed, imposed, imposed, 0));
    }
  s.suction = suction_targets(p, phase, geometry, water, s);
  s.suction_before = suctions_before(p, phase, geometry, s);
  s.structures = structure_setup(p, phase, ph, sm, SoilView{s.active, s.material, s.reduced, water, geometry});
  s.elastic_point = elastic_points(p, ph, sm, geometry, s.active, tol);
  for (std::size_t n = 0; n < mesh.nodes.size(); ++n)
    if (s.structures.node_active[n]) s.node_active[n] = true;
  number_equations(p, phase, ph, sm, tol, s);
  if (phase.type == Phase::Type::Consolidation)
    s.pressure = pressure_field({mesh, geometry, s.active, s.material, interface_faces(p, ph), s.structures.ties,
                                 phase.consolidation, p.gamma_w, tol});
  if (phase.type == Phase::Type::FullyCoupled) set_fully_coupled(p, phase, geometry, tol, s);
  if (phase.type == Phase::Type::Dynamic && phase.dynamics.consolidation) {
    std::vector<std::array<int, 2>> ties = s.structures.ties;
    if (sides_tied(phase))
      for (const auto& pair : tied_side_nodes(mesh, s.node_active, tol)) ties.push_back(pair);
    s.pressure = pressure_field({mesh, geometry, s.active, s.material, interface_faces(p, ph), ties,
                                 drainage_control(*phase.dynamics.consolidation), p.gamma_w, tol});
  }
  s.prescribed = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  s.f_target = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  for (std::size_t e = 0; e < ne; ++e) {
    if (!s.active[e]) continue;
    for (const StressPointGeometry& g : geometry[e]) {
      const double gamma = unit_weight(*s.material[e], water, g.x, static_cast<int>(e));
      for (std::size_t i = 0; i < mesh.elements[e].size(); ++i)
        s.f_target(dof(mesh.elements[e][i], 1)) -= gamma * g.N(static_cast<Eigen::Index>(i)) * g.dV;
    }
  }
  add_boundary_water(p, ph, water, s.active, s.f_target);
  add_line_loads(p, ph.loads, s, tol, s.f_target);
  add_point_loads(p, ph.point_loads, s.f_target);
  add_structure_loads(s.structures, s.f_target);
  if (phase.type == Phase::Type::Dynamic || phase.type == Phase::Type::Modal) {
    const auto dynamics = phase.type == Phase::Type::Dynamic ? dynamic_setup(p, phase, s, tol) : std::make_shared<DynamicSetup>(p, ph);
    dynamics->axisymmetric = p.axisymmetric;
    dynamics->added_mass = added_mass(p, phase, ph, s.active, tol, s.f_target.size());
    s.dynamics = dynamics;
  }
  return s;
}

class MovedPhase {
 public:
  MovedPhase(const Project& p, const Phase& phase, const std::vector<ElementGeometry>& drawn, const PhaseSetup& as_drawn)
      : p_(p), construction_(construction_phase(p, phase)), drawn_(drawn), structures_(as_drawn.structures),
        water_(p, construction_), updated_water_(construction_.updated_water),
        loads_(Eigen::VectorXd::Zero(as_drawn.f_target.size())) {
    const double tol = kGeometryTolerance * as_drawn.model_size;
    add_line_loads(p, construction_.loads, as_drawn, tol, loads_);
    add_point_loads(p, construction_.point_loads, loads_);
    add_plate_weight(structures_, loads_);
  }

  void move(const MeshMotion& motion, PhaseSetup& s, std::vector<ElementGeometry>& geometry) const {
    const Mesh& mesh = p_.mesh;
    s.position = moved_nodes(mesh, motion);
    s.axisymmetric = p_.axisymmetric;
    Eigen::VectorXd u = Eigen::VectorXd::Zero(s.f_target.size());
    for (std::size_t n = 0; n < motion.node.size(); ++n)
      for (int k = 0; k < 2; ++k) u(dof(static_cast<int>(n), k)) = k == 0 ? motion.node[n].x : motion.node[n].y;
    s.structures = moved_structures(structures_, u, StructurePosition::End);
    s.f_target = loads_;
    add_prestress(s.structures, s.f_target);
    for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
      if (!s.active[e]) continue;
      geometry[e] = moved_element(mesh, e, s.position, drawn_[e], p_.axisymmetric);
      const bool carries = carries_pore_pressure(*s.material[e]);
      for (std::size_t q = 0; q < geometry[e].size(); ++q) {
        const StressPointGeometry& g = geometry[e][q];
        const Point2 at = updated_water_ ? position_of(s, e, g.N) : g.x;
        if (updated_water_ && carries) s.p_steady[e][q] = water_.pressure(at);
        const double weight = unit_weight(*s.material[e], water_, at, static_cast<int>(e)) * motion.volume[e][q];
        for (std::size_t i = 0; i < mesh.elements[e].size(); ++i)
          s.f_target(dof(mesh.elements[e][i], 1)) -= weight * g.N(static_cast<Eigen::Index>(i));
      }
    }
    if (updated_water_)
      for (InterfaceElement& el : s.structures.interfaces)
        for (InterfacePair& pair : el.pairs)
          if (carries_pore_pressure(*s.material[static_cast<std::size_t>(el.soil_element)])) pair.p_w = water_.pressure(pair.at);
    add_moved_boundary_water(p_, construction_, water_, s, updated_water_, s.f_target);
  }

 private:
  Point2 position_of(const PhaseSetup& s, std::size_t e, const ShapeVector& N) const {
    Point2 x{0, 0};
    const std::vector<int>& nodes = p_.mesh.elements[e];
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      const Point2& q = s.position[static_cast<std::size_t>(nodes[i])];
      x.x += N(static_cast<Eigen::Index>(i)) * q.x, x.y += N(static_cast<Eigen::Index>(i)) * q.y;
    }
    return x;
  }

  const Project& p_;
  const Phase& construction_;
  const std::vector<ElementGeometry>& drawn_;
  StructureSetup structures_;
  PoreWater water_;
  bool updated_water_;
  Eigen::VectorXd loads_;
};

MeshMotion starting_motion(const Project& p, const Phase& phase, const std::vector<ElementGeometry>& drawn, const PhaseSetup& s,
                           const State& parent) {
  std::vector<std::array<int, 2>> pairs = s.structures.ties;
  for (const InterfaceElement& el : s.structures.interfaces)
    for (const InterfacePair& pair : el.pairs) pairs.push_back({pair.dofs[0] / kNodeDofs, pair.dofs[2] / kNodeDofs});
  const std::vector<bool> supported =
      supported_dofs(p.mesh, phase_fixities(p, phase), kGeometryTolerance * s.model_size, s.equation.size());
  return place_new_soil({p.mesh, drawn, s.active, parent.active, pairs, parent.held, supported, p.axisymmetric}, parent.motion);
}

void set_prescribed_increments(const State& state, PhaseSetup& s) {
  for (const PhaseSetup::PrescribedGroup& g : s.prescribed_groups) {
    const double D = g.target - (state.u(g.source) - state.u_origin(g.source));
    for (int d : g.dofs) s.prescribed(d) = D;
  }
}

void require_unchanged_prescribed(const Phase& ph, const PhaseSetup& s) {
  for (const PhaseSetup::PrescribedGroup& g : s.prescribed_groups)
    require_valid(std::fabs(s.prescribed(g.source)) <= kGeometryTolerance * s.model_size,
                  "phase (" + ph.name + ") : un déplacement imposé statique d'une phase dynamique garde la valeur atteinte par "
                  "la phase parente (un mouvement dans le temps se donne par line_motions)");
}

PhaseResult k0_phase(const Project& p, const std::vector<ElementGeometry>& geometry, const PhaseSetup& s, State& state) {
  const Mesh& mesh = p.mesh;
  const PoreWater water(p, p.phases[0]);
  int bounded = 0;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!s.active[e]) continue;
    const SoilMaterial& m = *s.material[e];
    for (std::size_t qi = 0; qi < geometry[e].size(); ++qi) {
      const Point2& x = geometry[e][qi].x;
      const double sigma_v = overburden_total_stress(mesh, s.active, s.material, water, x);
      PointState& ps = state.points[e][qi];
      const double p_w = m.drainage == SoilMaterial::Drainage::UndrainedC
                             ? water.pressure_at(static_cast<int>(e), geometry[e][qi].N, x)
                             : s.p_steady[e][qi];
      ps.consolidation = initial_consolidation(m, sigma_v + p_w);
      PointModelOptions at_point;
      at_point.start = &ps;
      const PointModel pm = point_model(m, x.y, at_point);
      const K0Stress k0 = k0_effective_stress(m, pm, sigma_v + s.p_steady[e][qi]);
      ps.sigma = k0.sigma;
      ps.status = k0.status;
      ps.D = elastic_tangent(pm, ps);
      ps.hardening = initial_history(pm, k0.sigma, k0nc_stress(m, pm, k0.sigma_p));
      start_barcelona(pm, ps.barcelona.suction, k0nc_stress(m, pm, k0.sigma_p), ps);
      if (k0.bounded) ++bounded;
    }
  }
  PhaseResult res;
  res.completed = true;
  res.sum_m_stage = 1;
  if (bounded > 0)
    res.message = "procédure K0 : " + std::to_string(bounded) +
                  " point(s) de contrainte bornés au critère de rupture (K0 modifié, avertissement)";
  return res;
}

PhaseResult phase_result(const Project& p, const StructureMesh& sm, const PhaseContext& ctx, const State& state, PhaseResult res) {
  const Mesh& mesh = ctx.mesh;
  const PhaseSetup& s = ctx.setup;
  res.displacement.resize(mesh.nodes.size());
  for (std::size_t n = 0; n < mesh.nodes.size(); ++n) {
    const int i = static_cast<int>(n);
    res.displacement[n] = {state.u(dof(i, 0)) - state.u_origin(dof(i, 0)), state.u(dof(i, 1)) - state.u_origin(dof(i, 1))};
  }
  res.element_active = s.active;
  res.mesh_motion = state.motion.node;
  res.time = state.time;
  const Eigen::VectorXd u = state.u - state.u_origin;
  res.stress.resize(mesh.elements.size());
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    auto& pts = res.stress[e];
    pts.resize(ctx.geometry[e].size());
    for (std::size_t qi = 0; qi < pts.size(); ++qi) {
      if (s.active[e]) pts[qi] = stress_point_result(ctx, state, e, qi, res.sum_msf);
      pts[qi].position = ctx.geometry[e][qi].x;
    }
  }
  res.structures = structure_results(p, sm, s.structures, state.structures, res.displacement, u);
  return res;
}

SoilStressAt soil_stress_of(const std::vector<ElementGeometry>& geometry, const std::vector<ElementState>& points) {
  return [&geometry, &points](int e, const Point2& x) {
    std::vector<Point2> at;
    std::vector<Stress4> sigma;
    for (std::size_t qi = 0; qi < geometry[static_cast<std::size_t>(e)].size(); ++qi) {
      at.push_back(geometry[static_cast<std::size_t>(e)][qi].x);
      sigma.push_back(points[static_cast<std::size_t>(e)][qi].sigma);
    }
    return linear_stress_fit(at, sigma, x);
  };
}

void record_unbalanced(const PhaseContext& ctx, State& state) {
  if (ctx.phase.type == Phase::Type::Dynamic || ctx.phase.type == Phase::Type::Thermal) return;
  state.velocity.resize(0);
  state.columns = {};
  state.unbalanced = internal_forces(ctx, state.points, state.structures) - ctx.setup.f_target;
  state.after_k0 = ctx.phase.type == Phase::Type::K0Procedure;
  if (!state.after_k0) return;
  for (std::size_t d = 0; d < ctx.setup.equation.size(); ++d)
    if (ctx.setup.equation[d] >= 0) state.unbalanced(static_cast<Eigen::Index>(d)) = 0;
}

State starting_state(const State& parent, const PhaseSetup& s, const std::vector<ElementGeometry>& geometry) {
  State st = parent;
  for (std::size_t e = 0; e < s.active.size(); ++e) {
    if (s.active[e] == parent.active[e]) continue;
    st.points[e] = ElementState(st.points[e].size());
    if (!s.active[e]) continue;
    for (std::size_t qi = 0; qi < st.points[e].size(); ++qi)
      st.points[e][qi].D = elastic_tangent(point_model(*s.material[e], geometry[e][qi].x.y, {}), PointState{});
  }
  st.active = s.active;
  st.structures = starting_structure_state(parent.structures, s.structures, soil_stress_of(geometry, st.points));
  if (st.p_steady.empty()) st.p_steady = s.p_steady;
  for (std::size_t e = 0; e < s.active.size(); ++e)
    if (s.active[e] != parent.active[e]) st.p_steady[e] = s.p_steady[e];
  return st;
}

void change_materials(const Project& p, const Phase& parent, const PhaseSetup& s,
                      const std::vector<ElementGeometry>& geometry, State& state) {
  const Phase& before = construction_phase(p, parent);
  const auto old_material = [&](std::size_t e) { return &material_of(p, before, p.mesh.element_cluster[e]); };
  const auto changed = [&](std::size_t e) {
    return s.active[e] && before.cluster_active[static_cast<std::size_t>(p.mesh.element_cluster[e])] &&
           old_material(e) != s.material[e];
  };
  for (std::size_t e = 0; e < s.active.size(); ++e) {
    if (!changed(e)) continue;
    for (std::size_t qi = 0; qi < state.points[e].size(); ++qi) {
      PointState& point = state.points[e][qi];
      change_material(*old_material(e), *s.material[e], geometry[e][qi].x.y, state.p_steady[e][qi] + point.p_excess,
                      s.p_steady[e][qi], point);
    }
    if (carries_pore_pressure(*old_material(e)) != carries_pore_pressure(*s.material[e])) state.p_steady[e] = s.p_steady[e];
  }
  const PoreWater water(p, before);
  for (const InterfaceElement& el : s.structures.interfaces) {
    const auto e = static_cast<std::size_t>(el.soil_element);
    if (!changed(e) || carries_pore_pressure(*old_material(e)) == carries_pore_pressure(*s.material[e])) continue;
    auto& points = state.structures.interfaces[static_cast<std::size_t>(el.interface)][static_cast<std::size_t>(el.edge)];
    for (std::size_t j = 0; j < el.pairs.size(); ++j)
      points[j].sigma_n += el.pairs[j].p_w - (carries_pore_pressure(*old_material(e)) ? water.pressure(el.pairs[j].x) : 0.0);
  }
}

State initial_state(const Project& p, const StructureMesh& sm, const std::vector<ElementGeometry>& geometry,
                    const PhaseSetup& s) {
  const Mesh& mesh = p.mesh;
  State state;
  state.structures = initial_structure_state(p, sm);
  state.u = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dof_count(p, sm)));
  state.u_origin = state.u;
  state.points.resize(mesh.elements.size());
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) state.points[e].resize(geometry[e].size());
  state.active = s.active;
  return state;
}

void clear_strain_history(State& state) {
  for (ElementState& points : state.points)
    for (PointState& point : points) {
      point.hardening.small_strain.H.setZero();
      point.pm4sand = {};
      point.pm4silt = {};
      point.norsand = {};
      point.ubc3d = {};
      point.hypoplastic.h.setZero();
      point.sanisand_ms.initialised = false;
    }
}

void set_void_ratios_in_place(State& state) {
  for (ElementState& points : state.points)
    for (PointState& point : points) point.volumetric_strain = 0, point.swelling = {}, point.viscoelastic = {};
}

void record_consolidation(const Phase& phase, const PhaseSetup& s, State& state) {
  for (std::size_t e = 0; e < s.active.size(); ++e) {
    if (!s.active[e] || !consolidates(*s.material[e], phase)) continue;
    for (PointState& point : state.points[e]) point.consolidation = consolidated(point.consolidation, point.sigma(1));
  }
}

void clear_coupled_pressures(const PhaseSetup& s, State& state) {
  for (std::size_t e = 0; e < state.points.size(); ++e)
    for (PointState& point : state.points[e]) {
      point.p_water.reset(), point.saturation = 1;
      if (s.active[e] && is_barcelona(*s.material[e])) count_suction(*s.material[e], 0, point);
    }
  state.coupled_water.clear();
}

PhaseResult not_calculated(const PhaseResult& parent, const std::string& reason) {
  PhaseResult skipped = parent;
  skipped.completed = false;
  skipped.sum_m_stage = 0;
  skipped.sum_msf = 1;
  skipped.steps = skipped.iterations = 0;
  skipped.history.clear();
  skipped.kept_steps.clear();
  skipped.thermal.history.clear();
  for (auto& t : skipped.tracked_nodes) t.displacement.clear(), t.temperature.clear();
  for (auto& t : skipped.tracked_stress_points) t.states.clear();
  skipped.message = reason;
  skipped.journal = {};
  return skipped;
}

RunOptions phase_options(const RunOptions& run, const PhaseControl& c) {
  RunOptions o = run;
  o.max_steps = c.max_steps.value_or(o.max_steps);
  o.max_iterations = c.max_iterations.value_or(o.max_iterations);
  o.tolerance = c.tolerance.value_or(o.tolerance);
  o.first_step = c.first_step.value_or(o.first_step);
  o.local_error = c.local_error.value_or(o.local_error);
  return o;
}

struct PhaseData {
  const std::vector<ElementGeometry>& geometry;
  const PhaseSetup& setup;
  std::function<void(State&)> follow;
};

bool must_be_held(Phase::Type type) {
  return type == Phase::Type::Plastic || type == Phase::Type::GravityLoading || type == Phase::Type::Consolidation ||
         type == Phase::Type::FullyCoupled;
}

PhaseResult result_at(const Project& project, const StructureMesh& sm, const PhaseContext& ctx, State state, const PhaseResult& at) {
  PhaseResult r;
  r.sum_m_stage = at.sum_m_stage, r.sum_msf = at.sum_msf;
  r.steps = at.steps, r.iterations = at.iterations;
  r.pore_pressure = at.pore_pressure;
  finish_prestress(ctx.setup.structures, at.sum_m_stage, state.structures);
  record_temperatures(ctx, state, r);
  r = phase_result(project, sm, ctx, state, std::move(r));
  r.time = at.time;
  return r;
}

int unknowns(const PhaseSetup& s, Phase::Type type) {
  using T = Phase::Type;
  if (type == T::K0Procedure) return 0;
  if (type == T::Thermal) return static_cast<int>(std::count(s.node_active.begin(), s.node_active.end(), true));
  const bool pressures = type == T::Consolidation || type == T::FullyCoupled;
  return s.free_count + (pressures ? s.pressure.free_count : 0);
}

PhaseJournal started_journal(const PhaseSetup& s, Phase::Type type, const RunOptions& o) {
  PhaseJournal j;
  j.calculated = true;
  j.started = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  j.unknowns = unknowns(s, type);
  j.tolerance = o.tolerance, j.first_step = o.first_step, j.local_error = o.local_error;
  j.max_steps = o.max_steps, j.max_iterations = o.max_iterations, j.threads = resolve_threads(o.threads);
  return j;
}

bool run_phase(const Project& project, const StructureMesh& sm, const PhaseData& data, const RunOptions& run_options,
               std::size_t i, TangentSolver& solver, State& state, PhaseResult& res) {
  const Phase& ph = project.phases[i];
  const std::vector<ElementGeometry>& geometry = data.geometry;
  const PhaseSetup& s = data.setup;
  const RunOptions options = phase_options(run_options, ph.control);
  const std::vector<ElementState> start = state.points;
  PhaseContext ctx{project.mesh, geometry, s, ph, options, static_cast<int>(i), &start, &project.tracked, data.follow, solver, {}, nullptr};
  PhaseJournal journal = started_journal(s, ph.type, options);
  const auto begun = std::chrono::steady_clock::now();
  JournalRecorder recorder(journal);
  ctx.journal = &recorder;
  ctx.result_at = [&](const State& now, const PhaseResult& at) { return result_at(project, sm, ctx, now, at); };
  bool cancelled = false;
  if (ph.type == Phase::Type::K0Procedure) {
    res = k0_phase(project, geometry, s, state);
    state.structures = starting_structure_state(state.structures, s.structures, soil_stress_of(geometry, state.points));
    record_step(ctx, state, res, 0);
    res.reaction = support_reactions(ctx, state, s.f_target);
  } else {
    const int flooded = ph.type == Phase::Type::FullyCoupled ? 0 : flooded_points(s, state);
    std::vector<UnrestrainedPart> free_parts;
    if (must_be_held(ph.type)) free_parts = unrestrained_parts(ctx, state);
    PhaseOutcome o = ph.type == Phase::Type::Safety          ? safety_phase(ctx, state)
                     : ph.type == Phase::Type::Consolidation ? consolidation_phase(ctx, state)
                     : ph.type == Phase::Type::FullyCoupled  ? fully_coupled_phase(ctx, state)
                     : ph.type == Phase::Type::Dynamic       ? dynamic_phase(ctx, state)
                     : ph.type == Phase::Type::Modal         ? modal_phase(ctx, state)
                     : ph.type == Phase::Type::Thermal       ? thermal_phase(ctx, state)
                                                             : plastic_phase(ctx, state);
    res = std::move(o.result);
    cancelled = o.cancelled;
    if (res.completed && res.message.empty() && flooded > 0)
      res.message = "succion annulée et pression d'eau établie dans la même phase (" + std::to_string(flooded) +
                    " point(s) de contrainte) : l'effondrement au mouillage est sous-estimé ; annuler d'abord la succion, puis "
                    "monter l'eau, ou calculer l'écoulement couplé (avertissement)";
    if (!free_parts.empty()) {
      const std::string reason = res.message.empty() ? "" : " (calcul : " + res.message + ")";
      res.message = described(free_parts) + reason;
      res.unrestrained = std::move(free_parts);
    }
    finish_prestress(s.structures, res.sum_m_stage, state.structures);
  }
  if (ph.parent < 0) set_void_ratios_in_place(state);
  prepare_tracked_points(ctx, res);
  record_unbalanced(ctx, state);
  if (!cancelled) cancelled = !report_progress(ctx, res, 0);
  if (cancelled) {
    res.completed = false;
    res.message = kInterrupted;
  }
  record_temperatures(ctx, state, res);
  res = phase_result(project, sm, ctx, state, std::move(res));
  finish_kept_steps(ctx, res);
  journal.warnings = journal_warnings(ph, options, res);
  journal.duration = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
  res.journal = std::move(journal);
  return !cancelled;
}

}

Results run(const Project& project, const RunOptions& options) {
  StructureMesh sm = structure_mesh(project.mesh);
  validate(project, sm);
  sm.embedded = embedded_layout(project);
  sm.hinges = hinge_count(project.structures);
  require_options(options);
  const Mesh& mesh = project.mesh;
  std::vector<ElementGeometry> drawn;
  drawn.reserve(mesh.elements.size());
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) drawn.push_back(element_geometry(mesh, e, project.axisymmetric));

  Results results;
  std::vector<State> final_state(project.phases.size());
  bool interrupted = false;
  TangentSolver solver(options.threads);
  for (std::size_t i = 0; i < project.phases.size(); ++i) {
    const Phase& ph = project.phases[i];
    PhaseSetup s = phase_setup(project, ph, drawn, sm);
    std::vector<ElementGeometry> geometry = drawn;
    std::optional<MovedPhase> moved;
    State state;
    if (i == 0) {
      state = initial_state(project, sm, geometry, s);
      set_suction_in_place(s, state);
      if (ph.type != Phase::Type::K0Procedure)
        state.structures = starting_structure_state(state.structures, s.structures, soil_stress_of(geometry, state.points));
    } else {
      const auto parent = static_cast<std::size_t>(ph.parent);
      if (interrupted || !results.phases[parent].completed) {
        results.phases.push_back(not_calculated(results.phases[parent], interrupted
                                                                            ? std::string(kInterrupted) + " : phase non calculée"
                                                                            : "phase parente non terminée : phase non calculée"));
        final_state[i] = final_state[parent];
        continue;
      }
      if (ph.type == Phase::Type::Thermal) s.p_steady = final_state[parent].p_steady;
      MeshMotion motion;
      if (ph.updated_mesh || !final_state[parent].motion.empty()) {
        moved.emplace(project, ph, drawn, s);
        motion = starting_motion(project, ph, drawn, s, final_state[parent]);
        moved->move(motion, s, geometry);
      }
      state = starting_state(final_state[parent], s, geometry);
      state.motion = std::move(motion);
      set_suction_in_place(s, state);
      change_materials(project, project.phases[parent], s, geometry, state);
      if (ph.reset_displacements) state.u_origin = state.u;
      if (ph.reset_small_strain) clear_strain_history(state);
    }
    if (ph.type != Phase::Type::FullyCoupled && ph.type != Phase::Type::Thermal) clear_coupled_pressures(s, state);
    if (has_temperatures(project, i)) set_temperatures(project, ph, construction_phase(project, ph), geometry, s, state);
    set_prescribed_increments(state, s);
    if (ph.type == Phase::Type::Dynamic) require_unchanged_prescribed(ph, s);
    PhaseResult res;
    std::function<void(State&)> follow;
    if (ph.updated_mesh)
      follow = [&, u = state.u](State& now) mutable {
        for (std::size_t n = 0; n < mesh.nodes.size(); ++n) {
          const int d = dof(static_cast<int>(n), 0);
          now.motion.node[n].x += now.u(d) - u(d), now.motion.node[n].y += now.u(d + 1) - u(d + 1);
        }
        u = now.u;
        moved->move(now.motion, s, geometry);
      };
    try {
      interrupted = !run_phase(project, sm, {geometry, s, follow}, options, i, solver, state, res);
    } catch (const UserModelStop& stop) {
      if (i == 0) throw Error("phase (" + ph.name + ") : " + stop.what());
      const auto parent = static_cast<std::size_t>(ph.parent);
      results.phases.push_back(not_calculated(results.phases[parent], stop.what()));
      final_state[i] = final_state[parent];
      continue;
    }
    state.held = s.structures.node_active;
    state.p_steady = s.p_steady;
    results.phases.push_back(std::move(res));
    record_consolidation(ph, s, state);
    final_state[i] = std::move(state);
  }
  return results;
}

}
