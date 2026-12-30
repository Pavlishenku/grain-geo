#pragma once
#include <vector>

#include "grain/geo/flow_conditions.h"
#include "grain/geo/point.h"

namespace grain::geo {

struct HeatBoundary {
  enum class Kind { Temperature, Flux, Convection };
  Kind kind = Kind::Temperature;
  Point2 a, b;
  double arc_angle = 0;
  double value = 0;
  double exchange = 0;
  double emissivity = 0;
  FlowTimeFunction variation;
};

struct HeatSource {
  enum class Kind { Volume, Line, Point };
  Kind kind = Kind::Volume;
  int cluster = -1;
  Point2 a, b;
  double power = 0;
  FlowTimeFunction variation;
};

struct HeatInterface {
  int line = -1;
  double conductance = 0;
};

struct HeatExchanger {
  std::vector<Point2> path;
  double heat_flow = 0;
  double conductance = 0;
  double heat_content = 0;
  double spacing = 1;
  double inlet = 0;
  FlowTimeFunction variation;
};

struct HeatExchangerState {
  std::vector<Point2> x;
  std::vector<double> T;
  double outlet = 0;
  double extracted = 0;
};

struct HeatConditions {
  std::vector<HeatBoundary> boundaries;
  std::vector<HeatSource> sources;
  std::vector<HeatInterface> interfaces;
  std::vector<HeatExchanger> exchangers;
};

struct HeatOptions {
  double theta = 1;
  bool stabilized = true;
  double tolerance = 1e-6;
  int max_iterations = 50;
  int startup_steps = 0;
};

}
