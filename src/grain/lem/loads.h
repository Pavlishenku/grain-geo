#pragma once
#include <vector>

#include "grain/lem/sliced_mass.h"

namespace grain::lem {

void validate_loads(const SlopeModel& model, const SoilColumns& columns);

std::vector<Load> linear_traction(const Point2& a, const Point2& b, const Point2& ta, const Point2& tb);

void add_ground_loads(const PreparedSlope& slope, double x0, double x1, Slice& slice);

void add_concentrated_loads(const PreparedSlope& slope, SlicedMass& mass);

void add_crack_water(const PreparedSlope& slope, Direction direction, SlicedMass& mass);

std::vector<ReinforcementForce> add_reinforcements(const PreparedSlope& slope, Direction direction, SlicedMass& mass);

}
