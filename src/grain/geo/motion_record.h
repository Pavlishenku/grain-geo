#pragma once
#include <optional>
#include <string>
#include <vector>

#include "grain/geo/dynamic_control.h"

namespace grain::geo {

enum class RecordFormat { At2, Smc, Columns };

struct MotionRecord {
  RecordFormat format = RecordFormat::Columns;
  std::string title;
  ImposedMotion::Quantity quantity = ImposedMotion::Quantity::Acceleration;
  std::vector<double> times, values;
  std::optional<double> time_step;
};

struct ColumnOptions {
  ImposedMotion::Quantity quantity = ImposedMotion::Quantity::Acceleration;
  double unit = 1;
  std::optional<double> time_step;
};

MotionRecord read_motion_record(const std::string& content, const ColumnOptions& options = {});

}
