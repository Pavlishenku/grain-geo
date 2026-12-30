#pragma once
#include <atomic>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "grain/core.h"
#include "grain/geo/design_approach.h"

namespace grain::geo {

struct StudyParameter {
  enum class Target {
    Soil,
    Plate,
    Geogrid,
    Anchor,
    EmbeddedBeam,
    Interface,
    Loads,
    WaterLevel
  };
  std::string name;
  Target target = Target::Soil;
  int index = -1;
  std::string quantity;
  LoadCategory category = LoadCategory::PermanentUnfavourable;
  std::vector<std::pair<std::string, double>> tied;
};

struct StudyCriterion {
  enum class Quantity {
    HorizontalDisplacement,
    VerticalDisplacement,
    Displacement,
    LargestDisplacement,
    SafetyFactor,
    StageMultiplier,
    AxialForce,
    ShearForce,
    BendingMoment
  };
  std::string name;
  Quantity quantity = Quantity::LargestDisplacement;
  int phase = -1;
  Point2 point;
  StructureCheck::Kind structure = StructureCheck::Kind::Plate;
  int index = -1;
};

struct StudyOptions {
  RunOptions run;
  int threads = 0;
  std::function<bool(int, int)> on_progress;
  const std::atomic<bool>* cancel = nullptr;
};

struct StudyRun {
  std::vector<double> parameters;
  std::vector<double> values;
  std::vector<bool> collapsed;
  std::string message;
  bool refused = false;
};

double reference_value(const Project& project, const StudyParameter& p);
void set_parameter(Project& project, const StudyParameter& p, double value);

class StudyModel {
 public:
  StudyModel(const Project& project, std::vector<StudyParameter> parameters, std::vector<StudyCriterion> criteria);

  const std::vector<StudyParameter>& parameters() const { return parameters_; }
  const std::vector<StudyCriterion>& criteria() const { return criteria_; }
  std::vector<double> reference() const;

  using Observer = std::function<void(std::size_t i, const Results& results)>;
  std::vector<StudyRun> run(const std::vector<std::vector<double>>& values, const StudyOptions& options = {},
                            const Observer& each = {}) const;
  int phase_index(int phase) const { return index_[static_cast<std::size_t>(phase)]; }

 private:
  StudyRun evaluate(const std::vector<double>& x, const RunOptions& options, Results& results) const;
  void read(const Results& results, StudyRun& out) const;
  double value(const StudyCriterion& c, std::size_t criterion, const PhaseResult& r) const;

  Project project_;
  std::vector<int> index_;
  std::vector<StudyParameter> parameters_;
  std::vector<StudyCriterion> criteria_;
  std::vector<int> node_;
};

}
