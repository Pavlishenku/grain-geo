#pragma once
#include <string>
#include <utility>
#include <vector>

#include "grain/core.h"
#include "grain/geo/monopile_curves.h"

namespace grain::geo {

struct DepthProfile {
  std::vector<std::pair<double, double>> points;
  double at(double z) const;
};

struct MonopileLayer {
  std::string name;
  double top = 0;
  double submerged_weight = 0;
  MonopileCurves curves;
  DepthProfile s_u, G_0;
};

struct WallThickness {
  double top = 0;
  double t = 0;
};

struct Monopile {
  double D = 0;
  double L = 0;
  double h = 0;
  std::vector<WallThickness> wall;
  double E = 210e9, nu = 0.3;
  double shear_factor = 0.5;
};

struct MonopileModel {
  Monopile pile;
  std::vector<MonopileLayer> layers;
  int elements = 20;
};

struct MonopileLoad {
  double H = 0, M = 0;
};

struct MonopileSection {
  double z = 0;
  double v = 0, psi = 0;
  double T = 0, M = 0;
  double p = 0, m = 0;
};

struct MonopileState {
  MonopileLoad load;
  double v_head = 0, psi_head = 0;
  double v_ground = 0, psi_ground = 0;
  double H_B = 0, M_B = 0;
  std::vector<MonopileSection> sections;
  int iterations = 0;
};

void validate(const MonopileModel& m);
std::vector<std::string> monopile_warnings(const MonopileModel& m);

MonopileSoilPoint monopile_soil(const MonopileModel& m, double z);
double wall_thickness(const Monopile& pile, double z);
double monopile_base(const MonopileModel& m);
int monopile_layer(const MonopileModel& m, double z);

std::vector<MonopileState> monopile_under_load(const MonopileModel& m, const MonopileLoad& load, const std::vector<double>& shares = {1});
std::vector<MonopileState> monopile_pushover(const MonopileModel& m, const MonopileLoad& load, const std::vector<double>& v_ground);

enum class MonopileComponent { p, m, H_B, M_B };
std::vector<std::pair<double, double>> monopile_reaction_curve(const MonopileModel& m, MonopileComponent c, double z, double x_max, int points);

std::string monopile_curves_csv(const MonopileModel& m, const std::vector<double>& depths, double v_max, double psi_max, int points);

}
