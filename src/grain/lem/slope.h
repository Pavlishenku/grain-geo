#pragma once
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "grain/geo/geometry.h"
#include "grain/geo/hydraulic.h"
#include "grain/geo/project.h"

namespace grain::lem {

using geo::Point2;

constexpr double kNotComputed = std::numeric_limits<double>::quiet_NaN();

struct SlopeMaterial {
  std::string name;
  double gamma_unsat = 18e3, gamma_sat = 20e3;
  enum class Strength { MohrCoulomb, Impenetrable, Envelope, HoekBrown, Anisotropic };
  Strength strength = Strength::MohrCoulomb;
  double c = 0, phi = 0;
  double c_inc = 0, y_ref = 0;
  enum class PoreWater { Model, Ratio, None };
  PoreWater pore_water = PoreWater::Model;
  double r_u = 0;
  std::vector<Point2> envelope;
  struct HoekBrown {
    double sigma_ci = 0, m_i = 0, GSI = 0, D = 0;
  };
  HoekBrown rock;
  struct Inclined {
    double angle = 0, c = 0, phi = 0;
  };
  std::vector<Inclined> anisotropy;
  enum class Suction { Ignored, Fredlund, Vanapalli };
  Suction suction = Suction::Ignored;
  double phi_b = 0;
  geo::HydraulicModel retention;
  double max_suction = std::numeric_limits<double>::infinity();
  struct ConsolidatedUndrained {
    double c_R = 0, phi_R = 0;
  };
  std::optional<ConsolidatedUndrained> consolidated_undrained;
};

struct PorePressureField {
  geo::Mesh mesh;
  std::vector<double> p_w;
};

struct ConcentratedLoad {
  Point2 at;
  double fx = 0, fy = 0;
};

struct Reinforcement {
  std::string name;
  Point2 head, tip;
  double tensile_strength = 0;
  double bond_strength = 0;
  double bonded_length = 0;
  double head_strength = 0;
  double spacing = 1;
  enum class Action { Active, Passive };
  Action action = Action::Active;
  enum class Orientation { Axial, Tangent };
  Orientation orientation = Orientation::Axial;
};

struct TensionCrack {
  double depth = 0;
  double water_height = 0;
};

struct SlopeModel {
  geo::Geometry geometry;
  std::vector<int> polygon_material;
  std::vector<SlopeMaterial> materials;
  geo::PhreaticLevel phreatic;
  double gamma_w = 9.81e3;
  double k_h = 0, k_v = 0;
  std::vector<geo::LineLoad> line_loads;
  std::vector<ConcentratedLoad> concentrated_loads;
  std::vector<Reinforcement> reinforcements;
  std::optional<TensionCrack> tension_crack;
  std::optional<PorePressureField> pore_field;
};

struct SlipSurface {
  enum class Kind { Circle, Polyline };
  Kind kind = Kind::Circle;
  Point2 centre;
  double radius = 0;
  std::vector<Point2> points;
  std::optional<Point2> moment_axis;
  std::vector<double> side_angles;
};
SlipSurface circle(const Point2& centre, double radius);
SlipSurface polyline(std::vector<Point2> points);

enum class Method {
  Fellenius, BishopSimplified, JanbuSimplified, JanbuCorrected, JanbuGeneralised, Spencer, MorgensternPrice,
  CorpsOfEngineers1, CorpsOfEngineers2, LoweKarafiath, Sarma
};

struct IntersliceFunction {
  enum class Kind { Constant, HalfSine, Trapezoid, Table };
  Kind kind = Kind::HalfSine;
  double start = 1, end = 1;
  std::vector<double> s, f;
};

enum class Direction { Automatic, Left, Right };

struct AnalysisOptions {
  Method method = Method::MorgensternPrice;
  IntersliceFunction interslice;
  double thrust_ratio = 1.0 / 3.0;
  int slices = 50;
  double tolerance = 1e-9;
  int max_iterations = 200;
  Direction direction = Direction::Automatic;
};

struct SliceResult {
  double x_left = 0, x_right = 0;
  double base_left = 0, base_right = 0;
  double top_left = 0, top_right = 0;
  double alpha = 0;
  double length = 0;
  int material = -1;
  double weight = 0;
  double u = 0;
  double N = 0, S = 0;
  double c = 0, phi = 0;
};

struct InterfaceResult {
  double x = 0;
  double base = 0, top = 0;
  double E = 0, X = 0;
  double thrust = kNotComputed;
  double side_angle = 0;
};

struct ReinforcementForce {
  int reinforcement = -1;
  Point2 at;
  double available = 0;
  enum class Limit { Tension, PullOut, Head };
  Limit limit = Limit::Tension;
};

struct SlopeWarning {
  enum class Kind { NegativeNormal, NegativeInterslice, ThrustOutside };
  Kind kind = Kind::NegativeNormal;
  std::vector<int> where;
  std::string message;
};

struct SlopeResult {
  double factor = kNotComputed;
  double F_moment = kNotComputed;
  double F_force = kNotComputed;
  double lambda = kNotComputed;
  double janbu_f0 = kNotComputed;
  double critical_acceleration = kNotComputed;
  Method method = Method::MorgensternPrice;
  Direction direction = Direction::Right;
  std::vector<Point2> surface;
  double weight = 0;
  double depth = 0;
  int iterations = 0;
  std::vector<SliceResult> slices;
  std::vector<InterfaceResult> interfaces;
  std::vector<ReinforcementForce> reinforcements;
  std::vector<SlopeWarning> warnings;
};

SlopeResult analyse(const SlopeModel& model, const SlipSurface& surface, const AnalysisOptions& options = {});

struct LambdaPoint {
  double lambda = 0;
  double F_moment = kNotComputed, F_force = kNotComputed;
};
std::vector<LambdaPoint> lambda_curve(const SlopeModel& model, const SlipSurface& surface,
                                      const AnalysisOptions& options, const std::vector<double>& lambdas);

}
