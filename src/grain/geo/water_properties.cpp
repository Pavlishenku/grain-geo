#include "grain/geo/water_properties.h"

#include <algorithm>
#include <cmath>

#include "grain/errors.h"

namespace grain::geo {

namespace {

constexpr double kGasConstant = 461.51805;
constexpr double kReferencePressure = 1e5;
constexpr double kTemperatureScale = 10;
constexpr double kUpperPole = 593, kLowerPole = 232;
constexpr double kTransportScale = 300;

struct Term {
  int power;
  double coefficient;
};
constexpr double kGibbsLog = -8.983025854;
constexpr Term kGibbsAlpha[] = {{4, -1.661470539e5}, {5, 2.708781640e6}, {7, -1.557191544e8}};
constexpr Term kGibbsBeta[] = {{2, -8.237426256e-1}, {3, 1.908956353}, {4, -2.017597384}, {5, 8.546361348e-1}};
constexpr double kVolumeConstant = 1.93763157e-2;
constexpr Term kVolumeAlpha[] = {
    {4, 6.74458446e3}, {5, -2.22521604e5}, {7, 1.00231247e8}, {8, -1.63552118e9}, {9, 8.32299658e9}};
constexpr Term kVolumeBeta[] = {{1, 5.78545292e-3},  {2, -1.53195665e-2}, {3, 3.11337859e-2},
                                {4, -4.23546241e-2}, {5, 3.38713507e-2},  {6, -1.19946761e-2}};
struct Power {
  double coefficient, exponent;
};
constexpr Power kViscosity[] = {{280.68, -1.9}, {511.45, -7.7}, {61.131, -19.6}, {0.45903, -40.0}};
constexpr Power kConductivity[] = {{0.80201, -0.32}, {-0.25992, -5.7}, {0.10024, -12.0}, {-0.032005, -15.0}};

double kelvin(double T) { return std::clamp(T, kLowestWaterTemperature, kHighestWaterTemperature) - kAbsoluteZero; }
bool outside(double T) { return T < kLowestWaterTemperature || T > kHighestWaterTemperature; }

template <std::size_t N>
double powers(const Power (&terms)[N], double T) {
  double sum = 0;
  for (const Power& p : terms) sum += p.coefficient * std::pow(T / kTransportScale, p.exponent);
  return sum;
}

struct Volume {
  double value, slope;
};
Volume specific_volume(double T) {
  const double alpha = kTemperatureScale / (kUpperPole - T), beta = kTemperatureScale / (T - kLowerPole);
  double v = kVolumeConstant, slope = 0;
  for (const Term& t : kVolumeAlpha) {
    v += t.coefficient * std::pow(alpha, t.power);
    slope += t.power * t.coefficient * std::pow(alpha, t.power + 1);
  }
  for (const Term& t : kVolumeBeta) {
    v += t.coefficient * std::pow(beta, t.power);
    slope -= t.power * t.coefficient * std::pow(beta, t.power + 1);
  }
  return {kGasConstant * kTemperatureScale / kReferencePressure * v, kGasConstant / kReferencePressure * slope};
}

void check(bool ok, const char* what) { require(ok, std::string("propriétés de l'eau : ") + what); }
bool positive(double v) { return std::isfinite(v) && v > 0; }

}

double water_density(double T) { return 1 / specific_volume(kelvin(T)).value; }

double water_expansion(double T) {
  if (outside(T)) return 0;
  const Volume v = specific_volume(kelvin(T));
  return v.slope / v.value;
}

double water_specific_heat(double T) {
  const double K = kelvin(T), tau = K / kTemperatureScale;
  const double alpha = kTemperatureScale / (kUpperPole - K), beta = kTemperatureScale / (K - kLowerPole);
  double sum = 0;
  for (const Term& t : kGibbsAlpha) sum += t.power * (t.power + 1) * t.coefficient * std::pow(alpha, t.power + 2);
  for (const Term& t : kGibbsBeta) sum += t.power * (t.power + 1) * t.coefficient * std::pow(beta, t.power + 2);
  return -kGasConstant * (kGibbsLog + tau * sum);
}

double water_viscosity(double T) { return 1e-6 * powers(kViscosity, kelvin(T)); }
double water_conductivity(double T) { return powers(kConductivity, kelvin(T)); }

double WaterProperties::density_at(double T) const { return model == Model::Iapws ? water_density(T) : density; }
double WaterProperties::specific_heat_at(double T) const { return model == Model::Iapws ? water_specific_heat(T) : specific_heat; }
double WaterProperties::conductivity_at(double T) const { return model == Model::Iapws ? water_conductivity(T) : conductivity; }
double WaterProperties::expansion_at(double T) const { return model == Model::Iapws ? water_expansion(T) : expansion; }
double WaterProperties::dilation(double T0, double T1) const {
  return model == Model::Iapws ? std::log(water_density(T0) / water_density(T1)) : expansion * (T1 - T0);
}
double WaterProperties::permeability_factor(double T) const {
  return model == Model::Iapws ? water_viscosity(20) / water_viscosity(T) : 1;
}

void validate(const WaterProperties& w) {
  check(positive(w.density), "la masse volumique ρ_w doit être > 0 [kg/m3]");
  check(positive(w.specific_heat), "la chaleur massique c_w doit être > 0 [J/kg/K]");
  check(positive(w.conductivity), "la conductivité λ_w doit être > 0 [W/m/K]");
  check(std::isfinite(w.expansion), "la dilatation β_w doit être finie [1/K]");
}

void validate(const IceProperties& i) {
  check(positive(i.density), "la masse volumique ρ_i de la glace doit être > 0 [kg/m3]");
  check(positive(i.specific_heat), "la chaleur massique c_i de la glace doit être > 0 [J/kg/K]");
  check(positive(i.conductivity), "la conductivité λ_i de la glace doit être > 0 [W/m/K]");
  check(positive(i.latent_heat), "la chaleur latente L_f doit être > 0 [J/kg]");
}

}
