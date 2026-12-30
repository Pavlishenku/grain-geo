#pragma once
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "grain/core.h"

namespace grain {

struct SupernodalTree {
  Eigen::Index n = 0;
  Eigen::VectorXi perm, iperm;
  std::vector<int> start;
  std::vector<std::vector<int>> rows;
  std::vector<int> parent;
  std::vector<std::vector<int>> children;
  int size() const { return static_cast<int>(parent.size()); }
  int width(int s) const { return start[static_cast<std::size_t>(s) + 1] - start[static_cast<std::size_t>(s)]; }
};

SupernodalTree supernodal_tree(const SpMat& full_pattern);

template <class Process>
bool process_tree(const SupernodalTree& t, int threads, const Process& process) {
  const int ns = t.size();
  if (threads <= 1) {
    std::vector<int> pos(static_cast<std::size_t>(t.n), -1);
    for (int s = 0; s < ns; ++s)
      if (!process(s, pos)) return false;
    return true;
  }
  std::vector<int> pending(static_cast<std::size_t>(ns), 0);
  std::vector<int> ready;
  for (int s = 0; s < ns; ++s) {
    pending[static_cast<std::size_t>(s)] = static_cast<int>(t.children[static_cast<std::size_t>(s)].size());
    if (pending[static_cast<std::size_t>(s)] == 0) ready.push_back(s);
  }
  std::reverse(ready.begin(), ready.end());
  std::mutex mu;
  std::condition_variable cv;
  int done = 0;
  bool failed = false;
  auto worker = [&] {
    std::vector<int> pos(static_cast<std::size_t>(t.n), -1);
    for (;;) {
      int s;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !ready.empty() || done == ns || failed; });
        if (done == ns || failed) return;
        s = ready.back();
        ready.pop_back();
      }
      const bool ok = process(s, pos);
      {
        std::lock_guard<std::mutex> lk(mu);
        if (!ok) failed = true;
        ++done;
        const int p = t.parent[static_cast<std::size_t>(s)];
        if (ok && p >= 0 && --pending[static_cast<std::size_t>(p)] == 0) ready.push_back(p);
      }
      cv.notify_all();
    }
  };
  std::vector<std::thread> th;
  for (int k = 0; k < threads; ++k) th.emplace_back(worker);
  for (std::thread& x : th) x.join();
  return !failed;
}

}
