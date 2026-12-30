#pragma once
#include <functional>

#include "grain/geo/mohr_coulomb.h"

namespace grain::geo {

using StrengthReturn = std::function<StressUpdate(double E, double nu, const Stress4& trial)>;

}
