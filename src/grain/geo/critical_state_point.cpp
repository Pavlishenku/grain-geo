#include "grain/geo/critical_state_point.h"

namespace grain::geo::critical_state {

Invariants invariants(const Stress4& sigma, double vertex) {
  Invariants v;
  v.p = -(sigma(0) + sigma(1) + sigma(2)) / 3;
  const Eigen::Vector4d s = sigma + v.p * kVolume;
  const double J2 = (s(0) * s(0) + s(1) * s(1) + s(2) * s(2)) / 2 + s(3) * s(3);
  const double J3 = s(2) * (s(0) * s(1) - s(3) * s(3));
  const double round = vertex * v.p;
  v.q = std::sqrt(3 * J2 + round * round);
  v.dq = 1.5 / v.q * Eigen::Vector4d(s(0), s(1), s(2), 2 * s(3)) - vertex * round / (3 * v.q) * kVolume;
  const double q3 = v.q * v.q * v.q;
  v.x = std::clamp(-13.5 * J3 / q3, -1.0, 1.0);
  const Eigen::Vector4d dJ3(s(0) * s(0) + s(3) * s(3) - 2 * J2 / 3, s(1) * s(1) + s(3) * s(3) - 2 * J2 / 3,
                            s(2) * s(2) - 2 * J2 / 3, 2 * s(3) * (s(0) + s(1)));
  v.dx = -13.5 * dJ3 / q3 - 3 * v.x / v.q * v.dq;
  return v;
}

Tangent4 isotropic_elasticity(double K, double G) {
  Tangent4 D = (K - 2 * G / 3) * kVolume * kVolume.transpose();
  D.diagonal() += Eigen::Vector4d(2 * G, 2 * G, 2 * G, G);
  return D;
}

Rate elastic_rate(const Tangent4& D, double e) {
  Rate r = Rate::Zero();
  r.topRows<4>() = D;
  r.row(kVoid) = (1 + e) * kVolume.transpose();
  return r;
}

}
