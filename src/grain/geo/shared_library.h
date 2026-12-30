#pragma once
#include <filesystem>
#include <string>

namespace grain::geo {

std::filesystem::path utf8_path(const std::string& path);

class SharedLibrary {
 public:
  explicit SharedLibrary(const std::string& path);
  void* symbol(const char* name) const;
  template <class Function>
  Function function(const char* name) const {
    return reinterpret_cast<Function>(symbol(name));
  }

 private:
  void* handle_ = nullptr;
};

}
