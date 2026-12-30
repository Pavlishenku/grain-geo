#pragma once
#include <optional>
#include <variant>

namespace grain::geo {

struct Reaction {
  double value = 0, slope = 0;
};

struct ConicParameters {
  double k = 0;
  double n = 0;
  double x_u = 0;
  double y_u = 0;
};
Reaction conic_reaction(const ConicParameters& c, double x);

struct DepthFunction {
  double constant = 0, slope = 0, amplitude = 0, rate = 0;
  enum class Over { Diameter, Length } over = Over::Diameter;
  double at(double z, double D, double L) const;
};

struct ConicFunctions {
  DepthFunction k, n, y_u;
  std::optional<DepthFunction> x_u;
  ConicParameters at(double z, double D, double L) const;
};

struct PisaCurves {
  enum class Normalisation { UndrainedStrength, VerticalStress } by = Normalisation::UndrainedStrength;
  ConicFunctions p, m, H_B, M_B;
};
PisaCurves cowden_till_curves();
PisaCurves bothkennar_clay_curves();
PisaCurves dunkirk_sand_curves(double relative_density);

struct ApiSandCurves {
  double phi = 0;
  std::optional<double> k;
  bool cyclic = false;
};
struct ApiSandCoefficients {
  double C_1 = 0, C_2 = 0, C_3 = 0;
};
ApiSandCoefficients api_sand_coefficients(double phi);
double api_sand_modulus_gradient(double phi);

struct MatlockCurves {
  double eps_50 = 0.01;
  double J = 0.5;
};

using MonopileCurves = std::variant<PisaCurves, ApiSandCurves, MatlockCurves>;

struct MonopileSoilPoint {
  double z = 0;
  double sigma_v = 0;
  double s_u = 0;
  double G_0 = 0;
};
struct PileSize {
  double D = 0, L = 0;
};

struct ShaftReaction {
  double p = 0, m = 0;
  double dp_dv = 0, dm_dpsi = 0, dm_dv = 0;
};
ShaftReaction shaft_reaction(const MonopileCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double psi);

struct BaseReaction {
  Reaction H, M;
};
BaseReaction base_reaction(const MonopileCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double psi);

void validate(const MonopileCurves& c);

}
