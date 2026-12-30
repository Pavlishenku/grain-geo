#pragma once
#include <cstddef>
#include <functional>

namespace grain {

void parallel_for(std::size_t n, int threads, const std::function<void(std::size_t)>& body);

int resolve_threads(int threads);

}
