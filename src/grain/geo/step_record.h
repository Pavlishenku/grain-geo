#pragma once
#include <cstddef>

#include "grain/geo/phase_solver.h"

namespace grain::geo {

PhaseResult::StressPoint stress_point_result(const PhaseContext& ctx, const State& state, std::size_t element, std::size_t point,
                                             double msf);

void record_step(const PhaseContext& ctx, const State& state, PhaseResult& res, int iterations);

bool keeps_step(const PhaseContext& ctx, const PhaseResult& res);

void finish_kept_steps(const PhaseContext& ctx, PhaseResult& res);

void prepare_tracked_points(const PhaseContext& ctx, PhaseResult& res);

}
