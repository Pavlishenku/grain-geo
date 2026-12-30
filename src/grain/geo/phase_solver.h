#pragma once
#include <Eigen/Dense>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "grain/geo/consolidation.h"
#include "grain/geo/flow_system.h"
#include "grain/geo/project.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/structure_model.h"
#include "grain/geo/triangle_element.h"
#include "grain/supernodal_lu.h"

namespace grain::geo {

struct ColumnState;
struct DynamicSetup;
struct PhaseHeat;

using ElementGeometry = std::vector<StressPointGeometry>;
using ElementState = std::vector<PointState>;
using PointStrains = std::vector<std::vector<Strain4>>;

struct MeshMotion {
  std::vector<Point2> node;
  std::vector<std::vector<double>> volume;
  bool empty() const { return node.empty(); }
};

struct State {
  Eigen::VectorXd u;
  Eigen::VectorXd u_origin;
  std::vector<ElementState> points;
  std::vector<bool> active;
  StructureState structures;
  double time = 0;
  std::vector<double> temperature;
  std::vector<std::vector<double>> point_temperature;
  StructureTemperatures structure_temperature;
  std::vector<double> coupled_water;
  std::vector<std::vector<double>> p_steady;
  Eigen::VectorXd unbalanced;
  bool after_k0 = false;
  Eigen::VectorXd velocity;
  std::array<std::shared_ptr<const ColumnState>, 2> columns;
  MeshMotion motion;
  std::vector<bool> held;
};

struct MovedGeometry {
  std::vector<ElementGeometry> soil;
  StructureSetup structures;
};

struct Response {
  std::vector<ElementState> soil;
  StructureState structures;
  std::shared_ptr<const MovedGeometry> moved = nullptr;
};

struct PhaseSetup {
  std::vector<bool> active;
  std::vector<bool> node_active;
  std::vector<const SoilMaterial*> material;
  std::vector<bool> reduced;
  std::vector<std::vector<double>> p_steady;
  std::vector<int> equation;
  int free_count = 0;
  Eigen::VectorXd f_target;
  double model_size = 1;
  StructureSetup structures;
  PointStrains free_strain;
  PointWeights water_dilation;
  std::shared_ptr<const PhaseHeat> heat;
  std::vector<std::vector<bool>> elastic_point;
  struct PrescribedGroup {
    int source = -1;
    double target = 0;
    std::vector<int> dofs;
  };
  std::vector<PrescribedGroup> prescribed_groups;
  struct MovedGroup {
    std::vector<int> dofs;
    double factor = 1;
    std::size_t motion = 0;
  };
  std::vector<MovedGroup> line_moved;
  Eigen::VectorXd prescribed;
  PressureField pressure;
  std::optional<FlowSystem> flow;
  std::shared_ptr<const DynamicSetup> dynamics;
  std::vector<Point2> position;
  bool axisymmetric = false;
  PointWeights suction;
  PointWeights suction_before;
};

double graded_tolerance(double tolerance, double lambda, double target);

struct PhaseContext {
  const Mesh& mesh;
  const std::vector<ElementGeometry>& geometry;
  const PhaseSetup& setup;
  const Phase& phase;
  const RunOptions& options;
  int index = 0;
  const std::vector<ElementState>* start = nullptr;
  const TrackedPoints* tracked = nullptr;
  std::function<void(State&)> follow;
  TangentSolver& solver;
  std::function<PhaseResult(const State&, const PhaseResult&)> result_at;
  JournalRecorder* journal = nullptr;
};

struct PhaseOutcome {
  PhaseResult result;
  bool cancelled = false;
};

PointModel model_at(const PhaseContext& ctx, std::size_t element, std::size_t point, double msf);
std::vector<std::vector<PointModel>> model_field(const PhaseContext& ctx, double msf);

double max_displacement(const PhaseContext& ctx, const State& state);

PhaseOutcome plastic_phase(const PhaseContext& ctx, State& state);
PhaseOutcome safety_phase(const PhaseContext& ctx, State& state);
PhaseOutcome consolidation_phase(const PhaseContext& ctx, State& state);
PhaseOutcome fully_coupled_phase(const PhaseContext& ctx, State& state);

std::vector<Point2> support_reactions(const PhaseContext& ctx, const State& state, const Eigen::VectorXd& f_ext);

bool report_progress(const PhaseContext& ctx, const PhaseResult& res, int iterations);

}
