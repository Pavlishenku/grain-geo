#include "grain/geo/calculation_queue.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <mutex>
#include <thread>

#include "grain/core.h"
#include "grain/parallel.h"

namespace grain::geo {

namespace {

class Supervisor {
 public:
  explicit Supervisor(const BatchOptions& options) : on_step_(options.on_step) {}

  bool stopped() const { return stop_; }

  bool goes_on(std::size_t project, const RunOptions::Progress& progress) {
    const std::lock_guard<std::mutex> alone(mutex_);
    if (stop_ || !on_step_) return !stop_;
    try {
      if (!on_step_(project, progress)) stop_ = true;
    } catch (...) {
      raised_ = std::current_exception();
      stop_ = true;
    }
    return !stop_;
  }

  void rethrow() const {
    if (raised_) std::rethrow_exception(raised_);
  }

 private:
  const std::function<bool(std::size_t, const RunOptions::Progress&)>& on_step_;
  std::mutex mutex_;
  std::atomic<bool> stop_{false};
  std::exception_ptr raised_;
};

BatchResult calculate(const Project& project, std::size_t index, RunOptions options, Supervisor& supervisor) {
  BatchResult out;
  bool interrupted = false;
  options.on_step = [&](const RunOptions::Progress& progress) {
    interrupted = !supervisor.goes_on(index, progress);
    return !interrupted;
  };
  const auto begin = std::chrono::steady_clock::now();
  try {
    out.results = run(project, options);
    out.status = interrupted ? BatchResult::Status::Stopped : BatchResult::Status::Calculated;
  } catch (const std::exception& refusal) {
    out.status = BatchResult::Status::Refused;
    out.message = refusal.what();
  }
  out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  return out;
}

}

int workers_of_queue(std::size_t n, int workers, int machine) {
  if (workers < 0) throw Error("file de calculs : nombre de calculs simultanés négatif");
  const std::size_t wanted = static_cast<std::size_t>(workers == 0 ? std::max(1, machine) : workers);
  return static_cast<int>(std::min(wanted, std::max<std::size_t>(1, n)));
}

int threads_per_calculation(int asked, int workers, int machine) {
  return asked != 0 ? asked : std::max(1, machine / std::max(1, workers));
}

void run_in_queue(std::size_t n, int workers, const std::function<void(std::size_t)>& job) {
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  std::vector<std::exception_ptr> raised(n);
  const auto work = [&] {
    while (!failed) {
      const std::size_t i = next++;
      if (i >= n) return;
      try {
        job(i);
      } catch (...) {
        raised[i] = std::current_exception();
        failed = true;
      }
    }
  };
  std::vector<std::thread> threads(static_cast<std::size_t>(workers_of_queue(n, workers, resolve_threads(0))));
  for (std::thread& t : threads) t = std::thread(work);
  for (std::thread& t : threads) t.join();
  for (const std::exception_ptr& e : raised)
    if (e) std::rethrow_exception(e);
}

std::vector<BatchResult> run_batch(const std::vector<Project>& projects, const BatchOptions& options) {
  const int machine = resolve_threads(0), workers = workers_of_queue(projects.size(), options.workers, machine);
  RunOptions each = options.run;
  each.threads = threads_per_calculation(options.run.threads, workers, machine);
  Supervisor supervisor(options);
  std::vector<BatchResult> out(projects.size());
  run_in_queue(projects.size(), workers, [&](std::size_t i) {
    if (!supervisor.stopped()) out[i] = calculate(projects[i], i, each, supervisor);
  });
  supervisor.rethrow();
  return out;
}

}
