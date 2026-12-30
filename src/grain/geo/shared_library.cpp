#include "grain/geo/shared_library.h"

#include "grain/core.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace grain::geo {

std::filesystem::path utf8_path(const std::string& path) { return std::u8string(path.begin(), path.end()); }

SharedLibrary::SharedLibrary(const std::string& path) {
  const std::filesystem::path file = std::filesystem::absolute(utf8_path(path));
  const auto refuse = [&](const std::string& why) { fail("bibliothèque « " + path + " » : " + why); };
  std::error_code none;
  if (!std::filesystem::is_regular_file(file, none)) refuse("fichier introuvable");
#if defined(_WIN32)
  handle_ = reinterpret_cast<void*>(LoadLibraryW(file.c_str()));
  if (!handle_) refuse("chargement refusé par le système (code " + std::to_string(GetLastError()) + ")");
#else
  handle_ = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle_) {
    const char* why = dlerror();
    refuse(std::string("chargement refusé par le système (") + (why ? why : "motif inconnu") + ")");
  }
#endif
}

void* SharedLibrary::symbol(const char* name) const {
#if defined(_WIN32)
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
  return dlsym(handle_, name);
#endif
}

}
