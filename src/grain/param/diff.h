#pragma once
#include <string>
#include <vector>

namespace grain::param {

std::vector<std::string> describe_change(const std::string& old_json, const std::string& new_json);

}
