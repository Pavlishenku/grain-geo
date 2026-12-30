#pragma once
#include <array>
#include <vector>

#include "grain/core.h"

namespace grain::geo {

using BeamVector = Eigen::Matrix<double, 5, 1>;
using BeamMatrix = Eigen::Matrix<double, 5, 5>;

struct BeamShapes {
  BeamVector v, psi, dpsi, gamma;
};
BeamShapes beam_shapes(double x, double l);

struct BeamGauss {
  double x, w;
};
const std::array<BeamGauss, 4>& beam_gauss();

struct BeamLine {
  std::vector<double> z;
  int elements() const { return int(z.size()) - 1; }
  int unknowns() const { return 2 * int(z.size()) + elements(); }
  std::array<int, 5> of(int e) const { return {2 * e, 2 * e + 1, 2 * int(z.size()) + e, 2 * e + 2, 2 * e + 3}; }
};
BeamLine beam_line(const std::vector<double>& stops, double size);

struct TubeSection {
  double A = 0, I = 0;
};
TubeSection thin_tube(double D, double t);

}
