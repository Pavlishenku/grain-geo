#pragma once
#include <vector>

#include "grain/geo/monopile.h"

namespace grain::geo {

struct TowerSegment {
  double height = 0, D_bottom = 0, D_top = 0, t = 0;
};

struct WindTurbine {
  std::vector<TowerSegment> tower;
  double E = 210e9, nu = 0.3;
  double density = 7850;
  double nacelle_mass = 0;
  double nacelle_inertia = 0;
  double nacelle_height = 0;
};

enum class MonopileSupport { SoilStiffness, ClampedAtGround };

struct MonopileModeShape {
  double z = 0, v = 0, psi = 0;
};
struct MonopileMode {
  double frequency = 0;
  double modal_mass = 0;
  std::vector<MonopileModeShape> shape;
};

std::vector<MonopileMode> monopile_modes(const MonopileModel& m, const WindTurbine& turbine, MonopileSupport support, int count);

}
