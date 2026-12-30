#pragma once
#include <functional>
#include <string>
#include <vector>

#include "grain/geo/project.h"
#include "grain/geo/stress_recovery.h"

namespace grain::geo {

enum class ExportContent { Soil, StressPoints, Structures };

enum class ExportedStructure { Plate = 0, Geogrid = 1, Interface = 2, EmbeddedBeam = 3, Anchor = 4, PointSpring = 5, LineSpring = 6 };

struct ExportField {
  std::string name;
  int components = 1;
  std::vector<double> values;
};

struct ExportGrid {
  std::vector<Point2> points;
  std::vector<std::vector<int>> cells;
  std::vector<int> cell_types;
  std::vector<ExportField> fields;
};

ExportGrid export_grid(const Project& project, const Results& results, int phase, ExportContent content,
                       Recovery recovery = Recovery::Extrapolation);

std::string vtu_text(const ExportGrid& grid);

struct CsvFormat {
  char separator = ',';
  char decimal = '.';
};
std::string csv_text(const ExportGrid& grid, const CsvFormat& format = {});

std::vector<std::string> write_paraview(const Project& project, const Results& results, const std::string& base,
                                        Recovery recovery = Recovery::Extrapolation,
                                        const std::function<void(int phase)>& before_phase = {});

}
