#pragma once
#include <functional>
#include <optional>
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

struct LiquefactionTest {
  double vertical_pressure = 101.3e3;
  std::optional<double> K0;
  double static_shear = 0;
  double pressure_ratio = 0.95;
  double shear_strain = 0.03;
  int most_cycles = 200;
};

struct LiquefactionPoint {
  double stress_ratio = 0;
  std::optional<double> cycles_to_pressure, cycles_to_strain;
};

using LiquefactionProgress = std::function<bool(double)>;

std::vector<LiquefactionPoint> liquefaction_curve(const SoilMaterial& m, const LiquefactionTest& test,
                                                  const std::vector<double>& stress_ratios,
                                                  const LiquefactionProgress& progress = {});

double cyclic_resistance(const SoilMaterial& m, const LiquefactionTest& test, double cycles,
                         const LiquefactionProgress& progress = {});

double cyclic_resistance_of_blow_count(double N1_60cs);
double relative_density_of_blow_count(double N1_60cs);

Pm4SandParameters pm4sand_of_blow_count(double N1_60cs, const LiquefactionTest& test = {}, const Pm4SandParameters& others = {},
                                        const LiquefactionProgress& progress = {});
double contraction_rate(Pm4SandParameters p, const LiquefactionTest& test, double stress_ratio, double cycles = 15,
                        const LiquefactionProgress& progress = {});
double contraction_rate(Pm4SiltParameters p, const LiquefactionTest& test, double stress_ratio, double cycles = 15,
                        const LiquefactionProgress& progress = {});

double densification_factor(Ubc3dParameters p, const LiquefactionTest& test, double stress_ratio, double cycles = 15,
                            const LiquefactionProgress& progress = {});

}
