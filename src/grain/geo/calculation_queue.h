#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

void run_in_queue(std::size_t n, int workers, const std::function<void(std::size_t)>& job);

int workers_of_queue(std::size_t n, int workers, int machine);
int threads_per_calculation(int asked, int workers, int machine);

struct BatchResult {
  enum class Status {
    Calculated,
    Refused,
    Stopped
  };
  Status status = Status::Stopped;
  Results results;
  std::string message;
  double seconds = 0;
};

struct BatchOptions {
  RunOptions run;
  int workers = 0;
  std::function<bool(std::size_t project, const RunOptions::Progress&)> on_step;
};

std::vector<BatchResult> run_batch(const std::vector<Project>& projects, const BatchOptions& options);

}
