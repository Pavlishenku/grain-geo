#pragma once
#include "grain/geo/phase_solver.h"

namespace grain::geo {

void validate_modal_phase(const Project& project, const Phase& phase, const std::string& who);

PhaseOutcome modal_phase(const PhaseContext& ctx, const State& state);

}
