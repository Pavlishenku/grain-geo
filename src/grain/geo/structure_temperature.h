#pragma once
#include <compare>
#include <map>
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

struct StructureSetup;

struct StructureElementId {
  enum class Kind { Plate, Geogrid, Embedded };
  Kind kind = Kind::Plate;
  int object = -1, element = -1;
  auto operator<=>(const StructureElementId&) const = default;
};

struct SectionTemperature {
  double mean = 0, difference = 0;
};
using StructureTemperatures = std::map<StructureElementId, std::vector<SectionTemperature>>;

struct SectionStrain {
  double axial = 0, curvature = 0;
};
using StructureStrains = std::map<StructureElementId, std::vector<SectionStrain>>;

struct SectionExpansion {
  double alpha = 0;
  double thickness = 0;
  SectionStrain strain(const SectionTemperature& change) const;
};
SectionExpansion plate_expansion(const PlateMaterial& m);

StructureTemperatures structure_temperatures(const StructureSetup& setup, const std::vector<double>& T);
StructureTemperatures combined(const StructureTemperatures& a, double factor, const StructureTemperatures& b);
StructureStrains thermal_strains(const StructureSetup& setup, const StructureTemperatures& T0, const StructureTemperatures& T1);

void validate_structure_heating(const Project& project, const Phase& phase, const std::string& who);

}
