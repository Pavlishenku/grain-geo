#pragma once
#include <Eigen/Dense>
#include <optional>
#include <string>
#include <vector>

#include "grain/geo/water_properties.h"

namespace grain::geo {

struct FreezingCurve {
  enum class Kind { Exponential, Table };
  Kind kind = Kind::Exponential;
  double freezing_temperature = 0;
  double residual = 0;
  double width = 0;
  std::vector<double> temperatures, fractions;
  double impedance = 0;
};

struct UnfrozenFraction {
  double value = 1, slope = 0;
};
UnfrozenFraction unfrozen_fraction(const FreezingCurve& c, double T);

struct ThermalMaterial {
  double density = 0;
  double specific_heat = 0;
  double conductivity_x = 0, conductivity_y = 0;
  double expansion_x = 0, expansion_y = 0, expansion_z = 0;
  std::optional<FreezingCurve> freezing;
};
void validate(const ThermalMaterial& m, const std::string& who);

struct ThermalState {
  double capacity = 0;
  Eigen::Vector2d conductivity{0, 0};
  double ice = 0, ice_slope = 0;
};
ThermalState thermal_state(const ThermalMaterial& m, const WaterProperties& water, const IceProperties& ice, double porosity, double S,
                           double T);

double mobility(const ThermalMaterial& m, const WaterProperties& water, double porosity, double S, double T);

struct ThermalDilation {
  Eigen::Vector4d skeleton = Eigen::Vector4d::Zero();
  double pores = 0;
};
ThermalDilation thermal_dilation(const ThermalMaterial& m, const WaterProperties& water, const IceProperties& ice, double porosity,
                                 double S, double T0, double T1);

}
