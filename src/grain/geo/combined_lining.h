#pragma once
#include <string>
#include <vector>

#include "structures.h"

namespace grain::geo {

struct LiningPart {
  std::string name;
  double E = 0;
  double nu = 0;
  double A = 0;
  double I = 0;
  double height = 0;
  double spacing = 1;
  double gamma = 0;
};

LiningPart lining_layer(const std::string& name, double E, double nu, double t, double gamma);

PlateMaterial combined_lining(const std::string& name, const std::vector<LiningPart>& parts);

struct LiningPartForces {
  double N = 0, Q = 0, M = 0;
  double sigma_left = 0, sigma_right = 0;
};

std::vector<LiningPartForces> lining_part_forces(const std::vector<LiningPart>& parts, double N, double Q, double M);

}
