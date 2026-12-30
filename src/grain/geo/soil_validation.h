#pragma once
#include <string>

#include "grain/geo/project.h"

namespace grain::geo {

void validate_soil_material(const SoilMaterial& m, const std::string& who);

void require_user_library(const SoilMaterial& m, const std::string& who);

}
