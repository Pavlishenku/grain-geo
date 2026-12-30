#include "grain/geo/monopile_beam.h"

#include <algorithm>
#include <cmath>

namespace grain::geo {

BeamShapes beam_shapes(double x, double l) {
  const double s = x / l;
  const double N[4] = {1 - 3 * s * s + 2 * s * s * s, l * (s - 2 * s * s + s * s * s), 3 * s * s - 2 * s * s * s, l * (s * s * s - s * s)};
  const double dN[4] = {6 * (s * s - s) / l, 1 - 4 * s + 3 * s * s, 6 * (s - s * s) / l, 3 * s * s - 2 * s};
  const double ddN[4] = {(12 * s - 6) / (l * l), (6 * s - 4) / l, (6 - 12 * s) / (l * l), (6 * s - 2) / l};
  const auto row = [](const double (&n)[4]) { return BeamVector(n[0], -n[1], n[1] + n[3], n[2], -n[3]); };
  BeamShapes out;
  out.gamma = BeamVector(0, 0, 1, 0, 0);
  out.v = row(N);
  out.psi = out.gamma - row(dN);
  out.dpsi = -row(ddN);
  return out;
}

const std::array<BeamGauss, 4>& beam_gauss() {
  static const std::array<BeamGauss, 4> points = [] {
    const double r = std::sqrt(6.0 / 5), a = std::sqrt((3 - 2 * r) / 7), b = std::sqrt((3 + 2 * r) / 7);
    const double wa = (18 + std::sqrt(30.0)) / 72, wb = (18 - std::sqrt(30.0)) / 72;
    return std::array<BeamGauss, 4>{{{(1 - b) / 2, wb}, {(1 - a) / 2, wa}, {(1 + a) / 2, wa}, {(1 + b) / 2, wb}}};
  }();
  return points;
}

BeamLine beam_line(const std::vector<double>& stops, double size) {
  BeamLine line;
  line.z = {stops.front()};
  for (std::size_t i = 1; i < stops.size(); ++i) {
    const double from = stops[i - 1], to = stops[i];
    if (!(to > from)) continue;
    const int n = std::max(1, int(std::ceil((to - from) / size - 1e-9)));
    for (int k = 1; k <= n; ++k) line.z.push_back(k == n ? to : from + (to - from) * k / n);
  }
  return line;
}

TubeSection thin_tube(double D, double t) { return {kPi * D * t, kPi * D * D * D * t / 8}; }

}
