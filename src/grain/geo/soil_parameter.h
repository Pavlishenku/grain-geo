#pragma once
#include <optional>
#include <string>

#include "grain/geo/project.h"

namespace grain::geo {

void set_soil_parameter(SoilMaterial& m, const std::string& name, double value);
std::optional<double> soil_parameter(const SoilMaterial& m, const std::string& name);

}
