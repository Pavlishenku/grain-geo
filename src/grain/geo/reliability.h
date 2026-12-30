#pragma once
#include <cstdint>
#include <vector>

#include "grain/design_point.h"
#include "grain/geo/study_run.h"
#include "grain/sampling.h"

namespace grain::geo {

struct RandomVariable {
  StudyParameter parameter;
  Distribution distribution;
};

struct RandomModel {
  std::vector<RandomVariable> variables;
  std::vector<std::vector<double>> correlation;
};

struct FailureLimit {
  StudyCriterion criterion;
  enum class Side { Below, Above };
  Side side = Side::Below;
  double limit = 1;
};

struct SamplingOptions {
  Sampling sampling = Sampling::LatinHypercube;
  int samples = 200;
  std::uint64_t seed = 1;
};

struct ReliabilityEstimate {
  FailureEstimate failure;
  Moments moments;
  int collapsed = 0;
  int excluded = 0;
};

struct ReliabilityStudy {
  std::vector<StudyRun> runs;
  std::vector<ReliabilityEstimate> estimates;
  bool interrupted = false;
};

ReliabilityStudy sample_reliability(const Project& project, const RandomModel& random, const std::vector<FailureLimit>& limits,
                                    const SamplingOptions& sampling = {}, const StudyOptions& options = {});

struct FormResult {
  DesignPoint point;
  std::vector<double> parameters;
  bool interrupted = false;
};

FormResult first_order_reliability(const Project& project, const RandomModel& random, const FailureLimit& limit,
                                   const DesignPointOptions& search = {}, const StudyOptions& options = {});

struct ImportanceResult {
  FormResult form;
  FailureEstimate failure;
  std::vector<StudyRun> runs;
  int collapsed = 0, excluded = 0;
  bool interrupted = false;
};

ImportanceResult importance_sampling(const Project& project, const RandomModel& random, const FailureLimit& limit, int samples = 100,
                                     std::uint64_t seed = 1, const DesignPointOptions& search = {}, const StudyOptions& options = {});

}
