#pragma once
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "grain/geo/heat.h"
#include "grain/geo/phase_solver.h"

namespace grain::geo {

class HeatSystem;

using PointValues = std::vector<std::vector<double>>;

struct PhaseHeat {
  HeatProblem problem;
  std::vector<double> start, target;
  std::optional<HeatSolution> steady;
  PointValues saturation;
  PointValues pending;
  StructureTemperatures structure_pending;
};

bool has_temperatures(const Project& project, std::size_t i);

void validate_thermal_phase(const Project& project, std::size_t i);

void set_temperatures(const Project& project, const Phase& phase, const Phase& construction,
                      const std::vector<ElementGeometry>& geometry, PhaseSetup& s, State& state);

PointValues stage_temperatures(const PhaseContext& ctx, double sum_m_stage);

void follow_stage(const PhaseContext& ctx, double sum_m_stage, State& state);

void record_temperatures(const PhaseContext& ctx, const State& state, PhaseResult& res);
double ice_saturation(const PhaseContext& ctx, const State& state, std::size_t element, std::size_t point);
double temperature_at(const PhaseContext& ctx, const std::vector<double>& nodal, std::size_t element, std::size_t point);

PhaseOutcome thermal_phase(const PhaseContext& ctx, State& state);

class CoupledTemperatures {
 public:
  CoupledTemperatures(const PhaseContext& ctx, const State& state);
  ~CoupledTemperatures();

  struct Step {
    Eigen::VectorXd unknowns;
    HeatSolution heat;
    std::vector<double> T;
    PointValues point_T;
    PointStrains skeleton;
    StructureTemperatures structure_T;
    StructureStrains structures;
    PointWeights pores;
    PointWeights mobility;
  };
  struct Interval {
    double t0 = 0, dt = 0;
    double lambda0 = 0, dlambda = 0;
  };
  Step step(const State& state, const Interval& interval, const std::vector<double>& p_w, const std::vector<double>& flow_T);
  double critical_time_step(const State& state) const;
  void accept(Step step, double t, State& state, PhaseResult& res);

 private:
  const PhaseContext& ctx_;
  std::unique_ptr<HeatSystem> system_;
  Eigen::VectorXd unknowns_;
};

}
