#pragma once
#include <optional>
#include <string>
#include <vector>

#include "project.h"

namespace grain::geo {

struct DesignApproach {
  std::string name;
  struct Actions {
    double permanent_unfavourable = 1, permanent_favourable = 1;
    double variable_unfavourable = 1, variable_favourable = 1;
    double accidental = 1;
  };
  struct Materials {
    double tan_phi = 1, cohesion = 1, undrained_strength = 1;
    double unit_weight = 1;
    double intact_rock_strength = 1;
  };
  struct Resistances {
    double plate = 1, geogrid = 1, anchor = 1;
    double pile_skin = 1, pile_base = 1;
  };
  Actions actions;
  Materials materials;
  Resistances resistances;
  double effects = 1;
};

enum class Eurocode7 { DA1_1, DA1_2, DA2, DA3 };
DesignApproach eurocode_7(Eurocode7 approach);

void validate(const DesignApproach& approach);

double load_factor(const DesignApproach::Actions& a, LoadCategory category);
LineLoad design_load(LineLoad load, const DesignApproach::Actions& a);
PointLoad design_load(PointLoad load, const DesignApproach::Actions& a);

SoilMaterial design_material(const SoilMaterial& m, const DesignApproach& approach);

std::vector<int> add_design_materials(Project& project, const DesignApproach& approach);

void set_design_values(Phase& phase, const Structures& structures, const DesignApproach& approach,
                       const std::vector<int>& design_material);

Phase design_phase(const Project& project, int source, const DesignApproach& approach,
                   const std::vector<int>& design_material, int parent);

struct StructureCheck {
  enum class Kind { Plate, Geogrid, Anchor, EmbeddedBeam };
  Kind kind = Kind::Plate;
  int index = -1;
  double N = 0, Q = 0, M = 0;
  std::optional<double> utilisation;
  Point2 at;
  std::optional<double> skin, base;
};

std::vector<StructureCheck> check_structures(const Project& project, int phase, const StructureResults& r,
                                             const DesignApproach& approach);

}
