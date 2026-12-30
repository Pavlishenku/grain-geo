#pragma once
#include <limits>
#include <optional>
#include <vector>

#include "grain/geo/point.h"

namespace grain::geo {

struct FlowTimeFunction {
  enum class Kind { Constant, Linear, Harmonic, Table };
  Kind kind = Kind::Constant;
  double rate = 0;
  double amplitude = 0, period = 0, phase = 0;
  std::vector<double> times, values;
};

double time_variation(const FlowTimeFunction& f, double t);

struct FlowBoundary {
  enum class Kind { Head, Flux, Seepage, Drain, Infiltration, Climate };
  Kind kind = Kind::Head;
  Point2 a, b;
  double arc_angle = 0;
  double head = 0;
  double flux = 0;
  FlowTimeFunction variation;
  double h_max = 0, s_max = std::numeric_limits<double>::infinity();
  std::optional<double> drain_head;
  double precipitation = 0, potential_evaporation = 0;
  FlowTimeFunction precipitation_variation, evaporation_variation;
  double air_humidity = 0.5, temperature = 20;
};

struct EvaporationFactor {
  double f = 1, derivative = 0;
};
EvaporationFactor evaporation_factor(double p_w, double air_humidity, double temperature);

struct FlowWell {
  Point2 a, b;
  double discharge = 0;
  FlowTimeFunction variation;
  std::optional<double> h_min;
};

struct FlowInterface {
  int line = -1;
  double leakance = std::numeric_limits<double>::infinity();
};

struct FlowConditions {
  std::vector<FlowBoundary> boundaries;
  std::vector<FlowWell> wells;
  std::vector<FlowInterface> interfaces;
};

}
