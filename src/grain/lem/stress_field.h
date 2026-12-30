#pragma once
#include <vector>

#include "grain/geo/project.h"
#include "grain/lem/slope.h"

namespace grain::lem {

struct StressSample {
  int element = -1;
  Point2 at;
  double sxx = 0, syy = 0, sxy = 0, p_w = 0;
};

struct StressField {
  geo::Mesh mesh;
  std::vector<StressSample> samples;
};

StressField stress_field(const geo::Mesh& mesh, const geo::PhaseResult& phase);

struct StressFieldOptions {
  int intervals = 100;
  Direction direction = Direction::Automatic;
};

struct StressFieldResult {
  double factor = 0;
  Direction direction = Direction::Right;
  double resisting = 0, mobilised = 0;
  struct Point {
    Point2 at;
    double length = 0;
    double alpha = 0;
    double sigma_n = 0;
    double u = 0;
    double tau_m = 0, tau_f = 0;
    int material = -1;
  };
  std::vector<Point> points;
};

StressFieldResult stress_field_factor(const SlopeModel& model, const SlipSurface& surface, const StressField& field,
                                      const StressFieldOptions& options = {});

}
