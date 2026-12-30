#pragma once
#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/project.h"

namespace grain::geo {

struct LabStage {
  enum class Control { Strain, Stress };
  std::string name;
  std::array<Control, 4> control{Control::Strain, Control::Strain, Control::Strain, Control::Strain};
  std::array<double, 4> increment{};
  bool undrained = false;
  double duration = 0;
  int steps = 50;
  double growth = 1;
  std::optional<double> suction;
};

struct LabTest {
  SoilMaterial material;
  std::array<double, 4> initial_stress{};
  enum class History { Isotropic, K0 };
  History history = History::Isotropic;
  double preconsolidation = 0;
  std::vector<LabStage> stages;
  double initial_suction = 0;
};

struct LabPoint {
  int stage = 0;
  double time = 0;
  std::array<double, 4> strain{}, stress{};
  double p_excess = 0;
  PlasticStatus status = PlasticStatus::Elastic;
  double preconsolidation = 0;
  double p = 0, q = 0, volumetric_strain = 0, deviatoric_strain = 0;
  double suction = std::numeric_limits<double>::quiet_NaN(), largest_suction = std::numeric_limits<double>::quiet_NaN();
  double void_ratio = std::numeric_limits<double>::quiet_NaN();
};

struct LabResult {
  std::vector<LabPoint> points;
  bool completed = false;
  std::string message;
  int integrations = 0;
};

LabResult run_lab_test(const LabTest& test, const std::function<bool(double)>& progress = {});

struct LabCycles {
  LabStage::Control control = LabStage::Control::Strain;
  double amplitude = 0;
  int count = 1;
};

struct TriaxialTest {
  double cell_pressure = 100e3;
  std::optional<double> axial_pressure;
  double preconsolidation = 0;
  bool undrained = false;
  double axial_strain = 0.1;
  std::optional<LabCycles> cycles;
  double duration = 0;
  int steps = 100;
};
LabTest triaxial_test(const SoilMaterial& m, const TriaxialTest& t);

struct OedometerTest {
  double initial_pressure = 1e3;
  std::optional<double> K0;
  double preconsolidation = 0;
  std::vector<double> pressures;
  double loading_time = 60;
  double load_duration = 0;
  std::optional<double> rate;
  double axial_strain = 0.1;
  int steps = 50;
};
LabTest oedometer_test(const SoilMaterial& m, const OedometerTest& t);

struct SimpleShearTest {
  double vertical_pressure = 100e3;
  std::optional<double> K0;
  double preconsolidation = 0;
  bool undrained = false;
  double shear_strain = 0.2;
  std::optional<LabCycles> cycles;
  double duration = 0;
  int steps = 100;
};
LabTest simple_shear_test(const SoilMaterial& m, const SimpleShearTest& t);

}
