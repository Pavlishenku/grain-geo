#pragma once
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace grain::geo {

struct ConePenetrationTest {
  std::string name;
  std::optional<double> x, y;
  std::optional<double> ground_level;
  std::optional<double> water_level;
  std::optional<double> area_ratio;
  std::vector<double> depth;
  std::vector<double> q_c, q_t;
  std::vector<double> f_s, u_2;
  std::vector<std::string> notes;

  bool has_friction() const;
  bool has_pore_pressure() const;
};

std::vector<ConePenetrationTest> read_cone_penetration_tests(std::string_view content);

void correct_cone_resistance(ConePenetrationTest& test, const std::vector<double>& given);

void check_cone_penetration_test(const ConePenetrationTest& test);

}
