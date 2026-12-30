#pragma once
#include <string>
#include <vector>

#include "grain/core.h"
#include "grain/json.h"

namespace grain {

struct JsonPatchConflict : Error {
  using Error::Error;
};

std::vector<std::string> json_pointer(const std::string& pointer);
const json::Value* json_at(const json::Value& document, const std::string& pointer);
bool json_equal(const json::Value& a, const json::Value& b);
json::Value json_patched(const json::Value& document, const json::Value& patch);

}
