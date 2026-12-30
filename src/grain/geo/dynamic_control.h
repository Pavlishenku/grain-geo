#pragma once
#include <memory>
#include <optional>
#include <vector>

#include "grain/geo/point.h"

namespace grain::geo {

struct RayleighDamping {
  double alpha = 0;
  double beta = 0;
};
RayleighDamping rayleigh_damping(double xi_1, double f_1, double xi_2, double f_2);

struct DynamicSignal {
  enum class Kind { Harmonic, Table };
  Kind kind = Kind::Harmonic;
  double amplitude = 1;
  double frequency = 1;
  double phase = 0;
  std::vector<double> times, values;
};
double signal_value(const DynamicSignal& s, double t);

struct ImposedMotion {
  enum class Quantity { Displacement, Velocity, Acceleration };
  Quantity quantity = Quantity::Acceleration;
  DynamicSignal signal;
};
struct Motion {
  double u = 0, v = 0, a = 0;
};
class MotionHistory {
 public:
  explicit MotionHistory(const ImposedMotion& motion);
  Motion at(double t) const;

 private:
  struct Piece {
    double t = 0;
    double c[5] = {0, 0, 0, 0, 0};
  };
  ImposedMotion::Quantity quantity_;
  double amplitude_ = 0, omega_ = 0, phase_ = 0;
  std::vector<Piece> pieces_;
};

template <class Load>
struct DynamicLoad {
  Load load;
  DynamicSignal signal;
};

struct LineMotion {
  int line = -1;
  Point2 direction{1, 0};
  ImposedMotion motion;
};

struct TimeIntegration {
  double beta = 0.25, gamma = 0.5;
  double alpha = 0;
};

struct DynamicBoundaries {
  enum class Side { Supported, Viscous, FreeField, Tied };
  enum class Base { Rigid, Viscous, Compliant };
  Side x_min = Side::Supported, x_max = Side::Supported;
  Base base = Base::Rigid;
  std::optional<ImposedMotion> base_x, base_y;
  double c1 = 1, c2 = 1;
};

struct DynamicDrainage {
  bool closed_x_min = true, closed_x_max = true, closed_y_min = true, closed_y_max = false;
  double theta = 1;
};

struct ModalControl {
  int n_modes = 10;
  bool tied_sides = false;
};

struct HydrodynamicMass {
  enum class Formula { Westergaard, Zangar };
  Point2 a, b;
  double y_base = 0, y_surface = 0;
  Formula formula = Formula::Westergaard;
};

struct DynamicOutput {
  std::vector<Point2> points, stress_points;
  double snapshot_interval = 0;
};

}
