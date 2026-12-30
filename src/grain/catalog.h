#pragma once
#include <optional>
#include <string>
#include <vector>

#include "grain/sections.h"

namespace grain {

std::string normalize_designation(const std::string& name);

std::optional<Section> catalog_section(const std::string& designation);

std::vector<std::string> catalog_designations();

}
