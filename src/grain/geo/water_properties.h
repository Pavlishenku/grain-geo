#pragma once

namespace grain::geo {

constexpr double kLowestWaterTemperature = -20, kHighestWaterTemperature = 110;
constexpr double kAbsoluteZero = -273.15;

double water_density(double T);
double water_expansion(double T);
double water_specific_heat(double T);
double water_viscosity(double T);
double water_conductivity(double T);

struct WaterProperties {
  enum class Model { Iapws, Constant };
  Model model = Model::Iapws;
  double density = 1000;
  double specific_heat = 4180;
  double conductivity = 0.6;
  double expansion = 2.1e-4;

  double density_at(double T) const;
  double specific_heat_at(double T) const;
  double conductivity_at(double T) const;
  double expansion_at(double T) const;
  double dilation(double T0, double T1) const;
  double permeability_factor(double T) const;
};

struct IceProperties {
  double density = 917;
  double specific_heat = 2100;
  double conductivity = 2.2;
  double latent_heat = 334e3;
};

void validate(const WaterProperties& w);
void validate(const IceProperties& i);

}
