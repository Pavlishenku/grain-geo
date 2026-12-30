#pragma once
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace grain::geo {

struct Phase;
struct PhaseResult;
struct Project;
struct Results;
struct RunOptions;

struct StepTrial {
  enum class Outcome {
    Accepted,
    NotConverged,
    TooLong,
    TurnsBack,
    Recalculated
  };
  double start = 0;
  double increment = 0;
  double time_increment = 0;
  bool arc_length = false;
  bool second_try = false;
  int iterations = 0;
  std::vector<double> errors;
  Outcome outcome = Outcome::NotConverged;
  double duration = 0;
};

struct PhaseJournal {
  bool calculated = false;
  std::int64_t started = 0;
  double duration = 0;
  int unknowns = 0;
  double tolerance = 0, first_step = 0;
  bool local_error = true;
  int max_steps = 0, max_iterations = 0, threads = 0;
  std::vector<StepTrial> trials;
  std::vector<std::string> warnings;
};

class JournalRecorder {
 public:
  explicit JournalRecorder(PhaseJournal& journal) : journal_(journal) {}

  void begin(StepTrial trial);
  void iteration(double error);
  void iterations(int count);
  void end(bool converged, double increment);
  void outcome(StepTrial::Outcome o);
  void discard();

 private:
  using Clock = std::chrono::steady_clock;
  PhaseJournal& journal_;
  Clock::time_point begun_;
};

std::vector<std::string> journal_warnings(const Phase& phase, const RunOptions& options, const PhaseResult& result);

std::string trial_outcome_name(StepTrial::Outcome o);

std::string journal_text(const Project& project, const Results& results);

}
