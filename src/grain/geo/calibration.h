#pragma once
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "grain/geo/lab_test.h"
#include "grain/geo/soil_parameter.h"
#include "grain/least_squares.h"

namespace grain::geo {

enum class LabReading {
  AxialStrain,
  VolumetricStrain,
  DeviatoricStrain,
  ShearStrain,
  Deviator,
  MeanStress,
  ShearStress,
  VerticalStress,
  HorizontalStress,
  ExcessPressure,
  Time,
  Stage,
};

struct LabCurve {
  std::string name;
  LabReading x = LabReading::AxialStrain, y = LabReading::Deviator;
  std::vector<std::pair<double, double>> points;
  double weight = 1;
  std::optional<double> scale;
  std::optional<int> stage;
};

struct LabExperiment {
  std::string name;
  std::function<LabTest(const SoilMaterial&)> test;
  std::vector<LabCurve> curves;
};

std::vector<std::pair<double, double>> lab_curve_path(const LabResult& result, const LabCurve& curve);
std::optional<std::vector<double>> read_lab_curve(const LabResult& result, const LabCurve& curve);

struct LabCalibration {
  LeastSquaresFit fit;
  std::vector<std::vector<std::vector<double>>> model;
};

struct SoilParameter {
  std::string name;
  BoundedParameter range;
  std::vector<std::pair<std::string, double>> tied;
};
SoilMaterial with_parameters(SoilMaterial base, const std::vector<SoilParameter>& parameters, const Eigen::VectorXd& x);

LabCalibration calibrate_soil(const std::function<SoilMaterial(const Eigen::VectorXd&)>& material,
                              const std::vector<LabExperiment>& experiments,
                              const std::vector<BoundedParameter>& parameters, const LeastSquaresOptions& options = {});

}
