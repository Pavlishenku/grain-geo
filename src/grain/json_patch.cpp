#include "grain/json_patch.h"

#include <algorithm>
#include <charconv>
#include <optional>

namespace grain {

using json::Array;
using json::Members;
using json::Value;

namespace {

using Path = std::vector<std::string>;

std::optional<std::size_t> rank(const std::string& name) {
  if (name.empty() || (name.size() > 1 && name[0] == '0')) return std::nullopt;
  std::size_t k = 0;
  const auto [end, failure] = std::from_chars(name.data(), name.data() + name.size(), k);
  if (failure != std::errc() || end != name.data() + name.size()) return std::nullopt;
  return k;
}

const Value* child(const Value& of, const std::string& name) {
  if (of.is_object()) return of.get(name);
  if (!of.is_array()) return nullptr;
  const auto k = rank(name);
  return k && *k < of.as_array().size() ? &of.as_array()[*k] : nullptr;
}

const Value* follow(const Value& document, const Path& path) {
  const Value* at = &document;
  for (const std::string& name : path)
    if (!(at = child(*at, name))) return nullptr;
  return at;
}

[[noreturn]] void nothing_at(const std::string& pointer) {
  throw Error("rien à l'emplacement « " + pointer + " » du document");
}

Value& holder(Value& document, const Path& path, const std::string& pointer) {
  Value* at = &document;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    at = const_cast<Value*>(child(*at, path[i]));
    if (!at) nothing_at(pointer);
  }
  return *at;
}

void add(Value& document, const Path& path, const std::string& pointer, const Value& v) {
  if (path.empty()) {
    document = v;
    return;
  }
  Value& in = holder(document, path, pointer);
  const std::string& name = path.back();
  if (in.is_object()) {
    in.set(name, v);
  } else if (in.is_array()) {
    Array& a = in.as_array();
    const auto k = name == "-" ? std::optional<std::size_t>(a.size()) : rank(name);
    if (!k || *k > a.size()) nothing_at(pointer);
    a.insert(a.begin() + std::ptrdiff_t(*k), v);
  } else {
    nothing_at(pointer);
  }
}

Value take(Value& document, const Path& path, const std::string& pointer) {
  const Value* found = follow(document, path);
  if (!found) nothing_at(pointer);
  Value out = *found;
  if (path.empty()) {
    document = Value();
    return out;
  }
  Value& in = holder(document, path, pointer);
  if (in.is_array()) {
    Array& a = in.as_array();
    a.erase(a.begin() + std::ptrdiff_t(*rank(path.back())));
  } else {
    Members left;
    for (const auto& m : in.members())
      if (m.first != path.back()) left.push_back(m);
    in = Value(std::move(left));
  }
  return out;
}

std::string text(const Value& operation, const char* member) {
  const Value* v = operation.is_object() ? operation.get(member) : nullptr;
  if (!v || !v->is_string()) throw Error("opération sans membre « " + std::string(member) + " »");
  return v->as_string();
}

const Value& value(const Value& operation) {
  const Value* v = operation.get("value");
  if (!v) throw Error("opération sans membre « value »");
  return *v;
}

void apply(Value& document, const Value& operation) {
  const std::string op = text(operation, "op"), pointer = text(operation, "path");
  const Path path = json_pointer(pointer);
  if (op == "add") {
    add(document, path, pointer, value(operation));
  } else if (op == "remove") {
    take(document, path, pointer);
  } else if (op == "replace") {
    const Value& v = value(operation);
    const Value* at = follow(document, path);
    if (!at) nothing_at(pointer);
    *const_cast<Value*>(at) = v;
  } else if (op == "test") {
    const Value* at = follow(document, path);
    if (!at || !json_equal(*at, value(operation)))
      throw JsonPatchConflict("la valeur attendue n'est pas à l'emplacement « " + pointer + " »");
  } else if (op == "move" || op == "copy") {
    const std::string source = text(operation, "from");
    const Path from = json_pointer(source);
    if (op == "copy") {
      const Value* at = follow(document, from);
      if (!at) nothing_at(source);
      add(document, path, pointer, Value(*at));
      return;
    }
    if (from.size() < path.size() && std::equal(from.begin(), from.end(), path.begin()))
      throw Error("« " + source + " » ne peut pas être déplacé dans lui-même");
    const Value v = take(document, from, source);
    add(document, path, pointer, v);
  } else {
    throw Error("opération inconnue : « " + op + " »");
  }
}

}

std::vector<std::string> json_pointer(const std::string& pointer) {
  Path out;
  if (pointer.empty()) return out;
  const auto malformed = [&] { return Error("emplacement mal écrit : « " + pointer + " »"); };
  if (pointer[0] != '/') throw malformed();
  for (std::size_t i = 0; i < pointer.size(); ++i) {
    if (pointer[i] == '/') {
      out.emplace_back();
    } else if (pointer[i] != '~') {
      out.back() += pointer[i];
    } else {
      const char next = i + 1 < pointer.size() ? pointer[++i] : ' ';
      if (next != '0' && next != '1') throw malformed();
      out.back() += next == '0' ? '~' : '/';
    }
  }
  return out;
}

const Value* json_at(const Value& document, const std::string& pointer) { return follow(document, json_pointer(pointer)); }

bool json_equal(const Value& a, const Value& b) {
  if (a.type() != b.type()) return false;
  switch (a.type()) {
    case Value::Type::Null: return true;
    case Value::Type::Bool: return a.as_bool() == b.as_bool();
    case Value::Type::Number: return a.as_number() == b.as_number();
    case Value::Type::String: return a.as_string() == b.as_string();
    case Value::Type::Array:
      return a.as_array().size() == b.as_array().size() &&
             std::equal(a.as_array().begin(), a.as_array().end(), b.as_array().begin(), json_equal);
    case Value::Type::Object: break;
  }
  return a.members().size() == b.members().size() && std::all_of(a.members().begin(), a.members().end(), [&](const auto& m) {
           const Value* other = b.get(m.first);
           return other && json_equal(m.second, *other);
         });
}

Value json_patched(const Value& document, const Value& patch) {
  if (!patch.is_array()) throw Error("une modification est une liste d'opérations");
  Value out = document;
  for (std::size_t k = 0; k < patch.as_array().size(); ++k) {
    const auto where = [&](const std::string& why) { return "opération " + std::to_string(k + 1) + " : " + why; };
    try {
      apply(out, patch.as_array()[k]);
    } catch (const JsonPatchConflict& e) {
      throw JsonPatchConflict(where(e.what()));
    } catch (const Error& e) {
      throw Error(where(e.what()));
    }
  }
  return out;
}

}
