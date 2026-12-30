#pragma once
#include <optional>
#include <vector>

#include "grain/lem/sliced_mass.h"

namespace grain::lem {

struct BaseStrength {
  double c = 0, tan_phi = 0, u = 0;
};

struct CanonicalSlice {
  double sin_a = 0, cos_a = 1, length = 0, width = 0;
  double ground_angle = 0;
  Point2 middle;
  double V = 0, H = 0, M = 0;
  double Vp = 0, Hp = 0, Mp = 0;
  double C = 0, U = 0, T = 0;
  CanonicalSlice at(double F) const;
};

struct CanonicalInterface {
  double x = 0, base = 0, top = 0;
};

struct CanonicalMass {
  std::vector<CanonicalSlice> slices;
  std::vector<CanonicalInterface> interfaces;
  Point2 axis;
};

Direction sliding_direction(const SlicedMass& mass, Direction asked);

CanonicalMass canonical_mass(const SlicedMass& mass, const std::vector<BaseStrength>& strength, Direction direction,
                             const Point2& earthquake, const std::optional<Point2>& axis);

struct EquilibriumState {
  double factor = kNotComputed, F_moment = kNotComputed, F_force = kNotComputed, lambda = kNotComputed;
  double janbu_f0 = kNotComputed;
  int iterations = 0;
  std::vector<double> N, S;
  std::vector<double> E, X, thrust;
};

EquilibriumState solve_equilibrium(const CanonicalMass& mass, const AnalysisOptions& options);

std::vector<LambdaPoint> solve_lambda_curve(const CanonicalMass& mass, const AnalysisOptions& options,
                                            const std::vector<double>& lambdas);

}
