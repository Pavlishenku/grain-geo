#include "grain/geo/monopile_curves.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kDegree = kPi / 180;
constexpr double kLeastRelativeDensity = 0.45, kLargestRelativeDensity = 0.9;
constexpr double kApiEarthPressure = 0.4;
constexpr double kApiCyclic = 0.9;
constexpr double kMatlockFirstPoint = 0.1;
constexpr double kMatlockPlateau = 8;

void need(bool ok, const std::string& message) {
  if (!ok) throw Error("monopieu : " + message);
}

DepthFunction constant(double c) { return {c, 0, 0, 0, DepthFunction::Over::Diameter}; }
DepthFunction linear(double c, double s) { return {c, s, 0, 0, DepthFunction::Over::Diameter}; }
DepthFunction over_length(double c, double s) { return {c, s, 0, 0, DepthFunction::Over::Length}; }

double strength(const PisaCurves& c, const MonopileSoilPoint& s) {
  return c.by == PisaCurves::Normalisation::UndrainedStrength ? s.s_u : s.sigma_v;
}

Reaction scaled(const ConicFunctions& f, const MonopileSoilPoint& s, const PileSize& pile, double r, double area, double length,
                double x) {
  if (!(r > 0)) return {};
  const Reaction y = conic_reaction(f.at(s.z, pile.D, pile.L), x * s.G_0 / (r * length));
  return {y.value * r * area, y.slope * s.G_0 * area / length};
}

ShaftReaction shaft(const PisaCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double psi) {
  const double r = strength(c, s), D = pile.D;
  ShaftReaction out;
  const Reaction p = scaled(c.p, s, pile, r, D, D, v);
  out.p = p.value, out.dp_dv = p.slope;
  if (c.by == PisaCurves::Normalisation::UndrainedStrength) {
    const Reaction m = scaled(c.m, s, pile, r, D * D, 1, psi);
    out.m = m.value, out.dm_dpsi = m.slope;
  } else if (r > 0) {
    const Reaction m = conic_reaction(c.m.at(s.z, D, pile.L), psi * s.G_0 / r);
    out.m = m.value * std::fabs(p.value) * D;
    out.dm_dpsi = m.slope * s.G_0 / r * std::fabs(p.value) * D;
    out.dm_dv = m.value * D * (p.value < 0 ? -1 : 1) * p.slope;
  }
  return out;
}

ShaftReaction shaft(const ApiSandCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double) {
  if (!(s.z > 0) || !(s.sigma_v > 0)) return {};
  const double D = pile.D;
  const ApiSandCoefficients C = api_sand_coefficients(c.phi);
  const double A = c.cyclic ? kApiCyclic : std::max(3 - 0.8 * s.z / D, kApiCyclic);
  const double ultimate = A * std::min(C.C_1 * s.z + C.C_2 * D, C.C_3 * D) * s.sigma_v;
  const double stiffness = c.k.value_or(api_sand_modulus_gradient(c.phi)) * s.z;
  const double t = std::tanh(stiffness * v / ultimate);
  ShaftReaction out;
  out.p = ultimate * t, out.dp_dv = stiffness * (1 - t * t);
  return out;
}

ShaftReaction shaft(const MatlockCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double) {
  if (!(s.s_u > 0)) return {};
  const double D = pile.D, y50 = 2.5 * c.eps_50 * D;
  const double ultimate = std::min(3 + s.sigma_v / s.s_u + c.J * s.z / D, 9.0) * s.s_u * D;
  const double x = std::fabs(v) / y50;
  double y = 1, slope = 0;
  if (x <= kMatlockFirstPoint) {
    slope = std::cbrt(kMatlockFirstPoint) / 2 / kMatlockFirstPoint;
    y = slope * x;
  } else if (x < kMatlockPlateau) {
    y = std::cbrt(x) / 2;
    slope = y / (3 * x);
  }
  ShaftReaction out;
  out.p = std::copysign(y, v) * ultimate, out.dp_dv = slope * ultimate / y50;
  return out;
}

BaseReaction base(const PisaCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double psi) {
  const double r = strength(c, s), D = pile.D;
  return {scaled(c.H_B, s, pile, r, D * D, D, v), scaled(c.M_B, s, pile, r, D * D * D, 1, psi)};
}
BaseReaction base(const ApiSandCurves&, const MonopileSoilPoint&, const PileSize&, double, double) { return {}; }
BaseReaction base(const MatlockCurves&, const MonopileSoilPoint&, const PileSize&, double, double) { return {}; }

}

Reaction conic_reaction(const ConicParameters& c, double x) {
  const double X = std::fabs(x) / c.x_u;
  if (X >= 1) return {std::copysign(c.y_u, x), 0};
  const double n = c.n, K = c.k * c.x_u / c.y_u;
  const double a = 1 - 2 * n, b = 2 * n * X - (1 - n) * (1 + K * X), q = (1 - n) * K * X - n * X * X;
  const double Y = n == 1 ? X : 2 * q / (-b + std::sqrt(std::max(b * b - 4 * a * q, 0.0)));
  const double F_X = 2 * n * (Y - X) - (1 - n) * K * (Y - 1), F_Y = -2 * n * (Y - X) + (1 - n) * (2 * Y - K * X - 1);
  const double slope = n == 1 ? 1 : F_Y != 0 ? -F_X / F_Y : 0;
  return {std::copysign(Y * c.y_u, x), slope * c.y_u / c.x_u};
}

double DepthFunction::at(double z, double D, double L) const {
  const double r = over == Over::Diameter ? z / D : z / L;
  return constant + slope * r + (amplitude != 0 ? amplitude * std::exp(rate * r) : 0);
}

ConicParameters ConicFunctions::at(double z, double D, double L) const {
  ConicParameters c;
  c.k = k.at(z, D, L), c.n = n.at(z, D, L), c.y_u = y_u.at(z, D, L);
  c.x_u = x_u ? x_u->at(z, D, L) : c.y_u / c.k;
  const auto where = [&] { return " à la profondeur " + std::to_string(z) + " m : hors du domaine des fonctions de profondeur"; };
  need(c.k > 0 && c.y_u > 0 && c.x_u > 0 && c.n >= 0 && c.n <= 1, "la courbe de réaction conique n'est pas définie" + where());
  need(c.k * c.x_u >= c.y_u * (1 - 1e-12), "la pente initiale k reste sous la sécante y_u / x_u" + where());
  return c;
}

PisaCurves cowden_till_curves() {
  PisaCurves c;
  c.by = PisaCurves::Normalisation::UndrainedStrength;
  c.p = {linear(10.60, -1.650), linear(0.9390, -0.03345), {10.70, 0, -7.101, -0.3085}, constant(241.4)};
  c.m = {linear(1.420, -0.09643), constant(0), linear(0.2899, -0.04775), std::nullopt};
  c.H_B = {linear(2.717, -0.3575), linear(0.8793, -0.03150), linear(0.4038, 0.04812), constant(235.7)};
  c.M_B = {linear(0.2146, -0.002132), linear(1.079, -0.1087), linear(0.8192, -0.08588), constant(173.1)};
  return c;
}

PisaCurves bothkennar_clay_curves() {
  PisaCurves c;
  c.by = PisaCurves::Normalisation::UndrainedStrength;
  c.p = {linear(12.05, -1.547), linear(0.7204, -0.002679), {7.743, 0, -3.945, -0.8456}, constant(173.8)};
  c.m = {linear(1.698, -0.1576), constant(0), linear(0.4862, -0.05674), std::nullopt};
  c.H_B = {linear(3.008, -0.2701), linear(0.3113, 0.04263), linear(0.5279, 0.06864), constant(291.5)};
  c.M_B = {linear(0.3409, -0.01995), linear(0.6990, -0.1155), linear(0.8756, -0.09195), constant(187.0)};
  return c;
}

PisaCurves dunkirk_sand_curves(double d) {
  need(d >= kLeastRelativeDensity && d <= kLargestRelativeDensity,
       "la densité relative du sable de Dunkerque doit être comprise dans [0,45 ; 0,9], domaine de calibration des courbes");
  PisaCurves c;
  c.by = PisaCurves::Normalisation::VerticalStress;
  c.p = {linear(8.731 - 0.6982 * d, -0.9178), constant(0.917 + 0.06193 * d), over_length(0.3667 + 25.89 * d, 0.3375 - 8.900 * d),
         constant(146.1 - 92.11 * d)};
  c.m = {constant(17.00), constant(0), over_length(0.2605, -(0.1989 - 0.2019 * d)), std::nullopt};
  c.H_B = {linear(6.505 - 2.985 * d, -(0.007969 + 0.4299 * d)), linear(0.09978 + 0.7974 * d, 0.004994 - 0.07005 * d),
           linear(0.09952 + 0.7996 * d, 0.03988 - 0.1606 * d), linear(0.5150 + 2.883 * d, 0.1695 - 0.7018 * d)};
  c.M_B = {constant(0.3515), constant(0.300 + 0.4986 * d), linear(0.09981 + 0.3710 * d, 0.01998 - 0.09041 * d), constant(44.89)};
  return c;
}

ApiSandCoefficients api_sand_coefficients(double phi_degrees) {
  const double phi = phi_degrees * kDegree, alpha = phi / 2, beta = kPi / 4 + phi / 2;
  const double K_0 = kApiEarthPressure, tan_b = std::tan(beta), tan_bp = std::tan(beta - phi), tan_p = std::tan(phi);
  const double K_a = std::pow(std::tan(kPi / 4 - phi / 2), 2);
  ApiSandCoefficients c;
  c.C_1 = K_0 * tan_p * std::sin(beta) / (tan_bp * std::cos(alpha)) + tan_b * tan_b * std::tan(alpha) / tan_bp +
          K_0 * tan_b * (tan_p * std::sin(beta) - std::tan(alpha));
  c.C_2 = tan_b / tan_bp - K_a;
  c.C_3 = K_a * (std::pow(tan_b, 8) - 1) + K_0 * tan_p * std::pow(tan_b, 4);
  return c;
}

double api_sand_modulus_gradient(double phi) {
  constexpr double kAngles[] = {25, 30, 35, 40}, kGradients[] = {5.4e6, 11e6, 22e6, 45e6};
  if (phi <= kAngles[0]) return kGradients[0];
  for (int i = 1; i < 4; ++i)
    if (phi <= kAngles[i])
      return kGradients[i - 1] + (kGradients[i] - kGradients[i - 1]) * (phi - kAngles[i - 1]) / (kAngles[i] - kAngles[i - 1]);
  return kGradients[3];
}

ShaftReaction shaft_reaction(const MonopileCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double psi) {
  return std::visit([&](const auto& curves) { return shaft(curves, s, pile, v, psi); }, c);
}

BaseReaction base_reaction(const MonopileCurves& c, const MonopileSoilPoint& s, const PileSize& pile, double v, double psi) {
  return std::visit([&](const auto& curves) { return base(curves, s, pile, v, psi); }, c);
}

void validate(const MonopileCurves& c) {
  if (const auto* sand = std::get_if<ApiSandCurves>(&c)) {
    need(sand->phi >= 20 && sand->phi <= 45, "l'angle de frottement du sable API doit être compris dans [20 ; 45] degrés");
    need(!sand->k || *sand->k > 0, "le gradient k du module initial doit être positif");
  } else if (const auto* clay = std::get_if<MatlockCurves>(&c)) {
    need(clay->eps_50 > 0 && clay->eps_50 < 1, "la déformation eps_50 doit être comprise dans ]0 ; 1[");
    need(clay->J >= 0, "le coefficient J de Matlock doit être positif ou nul");
  }
}

}
