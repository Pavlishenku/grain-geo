#pragma once
#include <optional>
#include <vector>

#include "grain/geo/study_run.h"

namespace grain::geo {

struct ParameterRange {
  StudyParameter parameter;
  double lower = 0, upper = 0;
};

struct SensitivityResult {
  StudyRun reference;
  std::vector<StudyRun> lower, upper;
  std::vector<std::vector<double>> change, score;
  std::vector<std::vector<int>> retained;
  std::vector<int> retained_for_any;
  bool interrupted = false;
};

SensitivityResult sensitivity(const Project& project, const std::vector<ParameterRange>& ranges,
                              const std::vector<StudyCriterion>& criteria, double threshold = 0.9,
                              const StudyOptions& options = {});

constexpr int kMostVariedParameters = 12;

struct VariationResult {
  std::vector<StudyRun> runs;
  struct Envelope {
    double lowest = 0, highest = 0;
    int lowest_run = -1, highest_run = -1;
  };
  std::vector<Envelope> criteria;
  struct PhaseEnvelope {
    int phase = -1;
    int runs = 0;
    std::vector<Point2> lowest_displacement, highest_displacement;
    StructureResults lowest, highest;
    std::vector<std::vector<PhaseResult::Step>> curves;
  };
  std::vector<PhaseEnvelope> phases;
  bool interrupted = false;
};

VariationResult variation(const Project& project, const std::vector<ParameterRange>& ranges,
                          const std::vector<StudyCriterion>& criteria, const StudyOptions& options = {});

}
