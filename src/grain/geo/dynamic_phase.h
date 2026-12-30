#pragma once
#include "grain/geo/phase_solver.h"

namespace grain::geo {

PhaseOutcome dynamic_phase(const PhaseContext& ctx, State& state);

}
