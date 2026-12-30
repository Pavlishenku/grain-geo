#pragma once
#include <string>

namespace grain::legacy {

std::string fortran_g(double x, int w, int d);
std::string fortran_f(double x, int w, int d);
std::string fortran_i(long long v, int w);

}
