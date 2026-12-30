#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "grain/lem/slope.h"

namespace grain::lem {

struct SurfaceConstraints {
  double minimum_depth = 0;
  double minimum_weight = 0;
  std::vector<std::vector<Point2>> excluded_zones;
};

struct SearchProgress {
  int evaluated = 0, total = 0;
  double factor = kNotComputed;
};

struct SearchOptions {
  AnalysisOptions analysis;
  SurfaceConstraints constraints;
  int threads = 0;
  std::function<bool(const SearchProgress&)> on_progress;
};

struct Range {
  double from = 0, to = 0;
  int count = 1;
  double at(int i) const { return count > 1 ? from + (to - from) * i / (count - 1) : (from + to) / 2; }
};

struct CircleGrid {
  Range x, y;
  Range radius;
  std::vector<std::array<Point2, 2>> tangents;
  int refinements = 12;
};

struct EntryExit {
  Range left, right;
  int radii = 10;
  int refinements = 12;
};

struct BlockSearch {
  struct Window {
    Range x, y;
  };
  std::vector<Window> windows;
  Range left_angle{45, 45, 1}, right_angle{45, 45, 1};
};

struct VertexSearch {
  SlipSurface start;
  int vertices = 12;
  int passes = 200;
  double tolerance = 1e-5;
  std::uint64_t seed = 1;
};

struct SwarmSearch {
  Range left, right;
  double depth = 0;
  int vertices = 10;
  int particles = 40, generations = 100;
  std::uint64_t seed = 1;
};

struct SearchResult {
  SlipSurface surface;
  SlopeResult result;
  struct Candidate {
    SlipSurface surface;
    double factor = 0;
  };
  std::vector<Candidate> candidates;
  int evaluated = 0;
  int without_mass = 0;
  int constrained = 0;
  int not_converged = 0;
  int unsound = 0;
  bool interrupted = false;
};

SearchResult search(const SlopeModel& model, const CircleGrid& family, const SearchOptions& options = {});
SearchResult search(const SlopeModel& model, const EntryExit& family, const SearchOptions& options = {});
SearchResult search(const SlopeModel& model, const BlockSearch& family, const SearchOptions& options = {});
SearchResult search(const SlopeModel& model, const VertexSearch& family, const SearchOptions& options = {});
SearchResult search(const SlopeModel& model, const SwarmSearch& family, const SearchOptions& options = {});

}
