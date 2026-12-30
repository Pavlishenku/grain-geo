#include "grain/geo/cpt_reader.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numbers>
#include <utility>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kNoValue = std::numeric_limits<double>::quiet_NaN();
constexpr double kSameDepth = 1e-9;

enum GefQuantity { kLength = 1, kConeResistance = 2, kFriction = 3, kPorePressure2 = 6, kInclination = 8, kInclinationNorth = 9, kInclinationEast = 10, kDepth = 11, kCorrectedResistance = 13 };
enum GefMeasurement { kAreaRatio = 3, kPreExcavated = 13, kGroundwater = 14 };

[[noreturn]] void refuse(const std::string& message) { throw Error("essai CPT : " + message); }
[[noreturn]] void refuse(std::size_t line, const std::string& message) { refuse("ligne " + std::to_string(line + 1) + " : " + message); }

std::string trimmed(std::string_view s) {
  const auto blank = " \t\r\n";
  const auto a = s.find_first_not_of(blank), b = s.find_last_not_of(blank);
  return a == std::string_view::npos ? std::string() : std::string(s.substr(a, b - a + 1));
}

std::string upper(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::toupper(c)); });
  return s;
}

std::vector<std::string> split(std::string_view s, char separator) {
  std::vector<std::string> out;
  for (std::size_t from = 0;;) {
    const auto at = s.find(separator, from);
    out.push_back(trimmed(s.substr(from, at == std::string_view::npos ? at : at - from)));
    if (at == std::string_view::npos) return out;
    from = at + 1;
  }
}

std::vector<std::string> lines_of(std::string_view content) {
  constexpr std::string_view kByteOrderMark = "\xEF\xBB\xBF";
  if (content.starts_with(kByteOrderMark)) content.remove_prefix(kByteOrderMark.size());
  return split(content, '\n');
}

std::optional<double> number(const std::string& word) {
  const char* first = word.data() + (word.starts_with('+') ? 1 : 0);
  const char* last = word.data() + word.size();
  double v = 0;
  const auto [end, error] = std::from_chars(first, last, v);
  if (first == last || error != std::errc() || end != last || !std::isfinite(v)) return std::nullopt;
  return v;
}

std::string metres(double v) {
  char text[32];
  std::snprintf(text, sizeof text, "%.2f", v);
  std::string s = text;
  std::replace(s.begin(), s.end(), '.', ',');
  return s + " m";
}

double pascals(const std::string& unit, const std::string& column) {
  static const std::map<std::string, double> known{
      {"PA", 1}, {"N/M2", 1}, {"KPA", 1e3}, {"KN/M2", 1e3}, {"MPA", 1e6}, {"MN/M2", 1e6}, {"N/MM2", 1e6}, {"BAR", 1e5}};
  std::string key = upper(trimmed(std::string_view(unit).substr(0, unit.find('('))));
  if (const auto square = key.find("\xC2\xB2"); square != std::string::npos) key.replace(square, 2, "2");
  key.erase(std::remove(key.begin(), key.end(), '^'), key.end());
  const auto it = known.find(key);
  if (it == known.end()) refuse("unité inconnue « " + unit + " » de la colonne " + column);
  return it->second;
}

std::string counted(std::size_t n, const std::string& noun) { return std::to_string(n) + " " + noun + (n > 1 ? "s" : ""); }

struct UncorrectedReadings {
  std::size_t from_file = 0;
  std::size_t no_pore_pressure = 0, no_area_ratio = 0;
  void add(const UncorrectedReadings& o) { from_file += o.from_file, no_pore_pressure += o.no_pore_pressure, no_area_ratio += o.no_area_ratio; }
};

UncorrectedReadings fill_corrected_resistance(ConePenetrationTest& t, const std::vector<double>& given) {
  UncorrectedReadings n;
  for (std::size_t i = 0; i < t.depth.size(); ++i) {
    const bool pressure = std::isfinite(t.u_2[i]);
    if (t.area_ratio && pressure) {
      t.q_t.push_back(t.q_c[i] + (1 - *t.area_ratio) * t.u_2[i]);
    } else if (std::isfinite(given[i])) {
      t.q_t.push_back(given[i]);
      ++n.from_file;
    } else {
      t.q_t.push_back(t.q_c[i]);
      ++(pressure ? n.no_area_ratio : n.no_pore_pressure);
    }
  }
  return n;
}

void note(ConePenetrationTest& t, const UncorrectedReadings& n) {
  if (n.from_file > 0) t.notes.push_back("q_t repris du fichier pour " + counted(n.from_file, "mesure") + ".");
  if (n.no_pore_pressure > 0) t.notes.push_back("q_t pris égal à q_c pour " + counted(n.no_pore_pressure, "mesure") + " (pression u2 non mesurée).");
  if (n.no_area_ratio > 0) t.notes.push_back("q_t pris égal à q_c pour " + counted(n.no_area_ratio, "mesure") + " (rapport d'aire du cône inconnu).");
}

}

void correct_cone_resistance(ConePenetrationTest& t, const std::vector<double>& given) { note(t, fill_corrected_resistance(t, given)); }

namespace {

struct GefColumn {
  std::string unit, name;
  int quantity = 0;
  std::optional<double> no_value;
};

struct GefHeader {
  std::vector<GefColumn> columns;
  std::map<int, std::pair<double, std::string>> measurements;
  char column_separator = ' ';
  std::string record_separator;
  std::size_t first_scan = 0;
};

char gef_separator(const std::string& value) { return value.empty() ? ' ' : value[0]; }

GefColumn& gef_column(GefHeader& h, const std::string& index, std::size_t line) {
  constexpr double kMostColumns = 1000;
  const auto i = number(index);
  if (!i || *i < 1 || *i > kMostColumns || *i != std::floor(*i)) refuse(line, "numéro de colonne invalide « " + index + " »");
  if (h.columns.size() < std::size_t(*i)) h.columns.resize(std::size_t(*i));
  return h.columns[std::size_t(*i) - 1];
}

std::optional<double> field_number(const std::vector<std::string>& fields, std::size_t i) {
  return i < fields.size() ? number(fields[i]) : std::nullopt;
}

GefHeader read_gef_header(const std::vector<std::string>& lines, ConePenetrationTest& t) {
  GefHeader h;
  for (std::size_t k = 0; k < lines.size(); ++k) {
    const std::string& line = lines[k];
    if (!line.starts_with('#')) continue;
    const auto equal = line.find('=');
    const std::string key = upper(trimmed(std::string_view(line).substr(1, equal == std::string::npos ? equal : equal - 1)));
    const std::string value = equal == std::string::npos ? std::string() : trimmed(std::string_view(line).substr(equal + 1));
    if (key == "EOH") {
      h.first_scan = k + 1;
      return h;
    }
    const std::vector<std::string> fields = split(value, ',');
    if (key == "COLUMNINFO") {
      if (fields.size() < 4 || !number(fields.back())) refuse(k, "colonne, unité, nom et numéro de grandeur attendus");
      GefColumn& c = gef_column(h, fields[0], k);
      c.unit = fields[1], c.name = fields[2], c.quantity = int(*number(fields.back()));
    } else if (key == "COLUMNVOID") {
      gef_column(h, fields[0], k).no_value = field_number(fields, 1);
    } else if (key == "COLUMNSEPARATOR") {
      h.column_separator = gef_separator(value);
    } else if (key == "RECORDSEPARATOR") {
      h.record_separator = value.substr(0, 1);
    } else if (key == "MEASUREMENTVAR") {
      const auto index = field_number(fields, 0), v = field_number(fields, 1);
      if (index && v) h.measurements[int(*index)] = {*v, fields.size() > 3 ? fields[3] : std::string()};
    } else if (key == "ZID") {
      t.ground_level = field_number(fields, 1);
    } else if (key == "XYID") {
      t.x = field_number(fields, 1), t.y = field_number(fields, 2);
    } else if (key == "TESTID") {
      t.name = value;
    }
  }
  refuse("la fin de l'en-tête (#EOH) manque");
}

struct GefScans {
  std::map<int, std::vector<double>> values;
  bool has(int quantity) const { return values.count(quantity) > 0; }
  const std::vector<double>& operator[](int quantity) const { return values.at(quantity); }
};

std::vector<std::string> scan_words(const std::string& line, const GefHeader& h) {
  std::string text = line;
  if (!h.record_separator.empty() && h.record_separator[0] != h.column_separator)
    if (const auto end = text.find(h.record_separator); end != std::string::npos) text = trimmed(std::string_view(text).substr(0, end));
  if (h.column_separator != ' ') return split(text, h.column_separator);
  std::vector<std::string> words = split(text, ' ');
  std::vector<std::string> out;
  for (const std::string& w : words)
    for (std::string& part : split(w, '\t'))
      if (!part.empty()) out.push_back(std::move(part));
  return out;
}

GefScans read_gef_scans(const std::vector<std::string>& lines, const GefHeader& h) {
  GefScans scans;
  for (std::size_t k = h.first_scan; k < lines.size(); ++k) {
    if (lines[k].empty()) continue;
    const std::vector<std::string> words = scan_words(lines[k], h);
    if (words.size() < h.columns.size()) refuse(k, std::to_string(h.columns.size()) + " colonnes attendues, " + std::to_string(words.size()) + " lues");
    for (std::size_t c = 0; c < h.columns.size(); ++c) {
      if (h.columns[c].quantity == 0) continue;
      const auto v = number(words[c]);
      if (!v) refuse(k, "« " + words[c] + " » n'est pas un nombre");
      const bool missing = h.columns[c].no_value && *v == *h.columns[c].no_value;
      scans.values[h.columns[c].quantity].push_back(missing ? kNoValue : *v);
    }
  }
  return scans;
}

double gef_cosine(const GefScans& s, std::size_t k) {
  constexpr double kDegree = std::numbers::pi / 180;
  const auto tangent = [&](int quantity) {
    const double i = s.has(quantity) ? s[quantity][k] : 0.0;
    return std::isfinite(i) ? std::tan(i * kDegree) : 0.0;
  };
  const double resultant = tangent(kInclination), north = tangent(kInclinationNorth), east = tangent(kInclinationEast);
  const double square = resultant != 0 ? resultant * resultant : north * north + east * east;
  return 1 / std::sqrt(1 + square);
}

std::vector<double> gef_depths(const GefScans& s, std::vector<std::string>& notes) {
  const int from = s.has(kDepth) ? kDepth : kLength;
  if (!s.has(from)) refuse("aucune colonne de longueur de pénétration (grandeur 1) ni de profondeur (grandeur 11)");
  std::vector<double> z = s[from];
  if (std::none_of(z.begin(), z.end(), [](double v) { return v > 0; }) && std::any_of(z.begin(), z.end(), [](double v) { return v < 0; })) {
    for (double& v : z) v = -v;
    notes.push_back("Profondeurs comptées négativement dans le fichier : signe changé.");
  }
  if (from == kDepth) return z;
  if (!s.has(kInclination) && !s.has(kInclinationNorth) && !s.has(kInclinationEast)) {
    notes.push_back("Profondeur prise égale à la longueur de pénétration (inclinaison non mesurée).");
    return z;
  }
  double length = 0, depth = 0;
  for (std::size_t k = 0; k < z.size(); ++k) {
    if (!std::isfinite(z[k])) continue;
    depth += (z[k] - length) * gef_cosine(s, k);
    length = z[k];
    z[k] = depth;
  }
  notes.push_back("Profondeur corrigée de l'inclinaison du cône.");
  return z;
}

void set_gef_water(ConePenetrationTest& t, const GefHeader& h) {
  const auto it = h.measurements.find(kGroundwater);
  if (it == h.measurements.end()) return;
  const auto& [value, description] = it->second;
  const std::string text = upper(description);
  const bool depth = text.find("DEPTH") != std::string::npos || text.find("DIEPTE") != std::string::npos;
  const std::string quoted = "Nappe du fichier : " + metres(value) + (description.empty() ? "" : " (« " + description + " »)");
  if (depth && !t.ground_level) {
    t.notes.push_back(quoted + ", non reprise : la cote du sol manque.");
    return;
  }
  t.water_level = depth ? *t.ground_level - value : value;
  t.notes.push_back(quoted + (depth ? ", lue comme une profondeur sous le sol ; à vérifier." : ", lue comme une cote ; à vérifier."));
}

ConePenetrationTest read_gef(const std::vector<std::string>& lines) {
  ConePenetrationTest t;
  const GefHeader h = read_gef_header(lines, t);
  if (h.columns.empty()) refuse("aucune colonne décrite (#COLUMNINFO)");
  const GefScans s = read_gef_scans(lines, h);
  if (s.values.empty()) refuse("aucune mesure");
  if (!s.has(kConeResistance)) refuse("aucune colonne de résistance au cône (grandeur 2)");
  if (const auto a = h.measurements.find(kAreaRatio); a != h.measurements.end() && a->second.first > 0 && a->second.first <= 1) t.area_ratio = a->second.first;
  set_gef_water(t, h);

  const std::vector<double> depths = gef_depths(s, t.notes);
  const auto unit = [&](int quantity) {
    const auto c = std::find_if(h.columns.begin(), h.columns.end(), [&](const GefColumn& x) { return x.quantity == quantity; });
    return c == h.columns.end() ? 1.0 : pascals(c->unit, c->name);
  };
  const auto value = [&](int quantity, double scale, std::size_t k) { return s.has(quantity) ? s[quantity][k] * scale : kNoValue; };
  const double q_unit = unit(kConeResistance), f_unit = unit(kFriction), u_unit = unit(kPorePressure2), t_unit = unit(kCorrectedResistance);
  std::vector<double> given;
  std::size_t skipped = 0;
  for (std::size_t k = 0; k < depths.size(); ++k) {
    const double q = value(kConeResistance, q_unit, k);
    const bool increasing = t.depth.empty() || depths[k] > t.depth.back() + kSameDepth;
    if (!std::isfinite(q) || !std::isfinite(depths[k]) || depths[k] < 0 || !increasing) {
      ++skipped;
      continue;
    }
    t.depth.push_back(depths[k]);
    t.q_c.push_back(q);
    t.f_s.push_back(value(kFriction, f_unit, k));
    t.u_2.push_back(value(kPorePressure2, u_unit, k));
    given.push_back(value(kCorrectedResistance, t_unit, k));
  }
  if (t.depth.empty()) refuse("aucune mesure de la résistance au cône");
  if (skipped > 0) t.notes.push_back(counted(skipped, "ligne") + " sans résistance au cône ou sans avance du cône, non reprise" + (skipped > 1 ? "s." : "."));
  if (const auto p = h.measurements.find(kPreExcavated); p != h.measurements.end() && p->second.first > 0)
    t.notes.push_back("Avant-trou jusqu'à " + metres(p->second.first) + ".");
  correct_cone_resistance(t, given);
  return t;
}

struct AgsGroup {
  std::map<std::string, std::size_t> headings;
  std::vector<std::string> units;
  struct Row {
    std::size_t line;
    std::vector<std::string> cells;
  };
  std::vector<Row> rows;

  std::string text(const Row& r, const std::string& heading) const {
    const auto it = headings.find(heading);
    return it == headings.end() || it->second >= r.cells.size() ? std::string() : r.cells[it->second];
  }
  std::optional<double> value(const Row& r, const std::string& heading) const {
    const std::string word = text(r, heading);
    if (word.empty()) return std::nullopt;
    const auto v = number(word);
    if (!v) refuse(r.line, heading + " : « " + word + " » n'est pas un nombre");
    return v;
  }
  double stress_unit(const std::string& heading) const {
    const auto it = headings.find(heading);
    return it == headings.end() || it->second >= units.size() ? 1.0 : pascals(units[it->second], heading);
  }
  double stress(const Row& r, const std::string& heading, double unit) const {
    const auto v = value(r, heading);
    return v ? *v * unit : kNoValue;
  }
};

std::vector<std::string> csv_cells(const std::string& line) {
  std::vector<std::string> cells(1);
  bool quoted = false;
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (c == '"' && quoted && i + 1 < line.size() && line[i + 1] == '"') {
      cells.back() += c;
      ++i;
    } else if (c == '"') {
      quoted = !quoted;
    } else if (c == ',' && !quoted) {
      cells.emplace_back();
    } else {
      cells.back() += c;
    }
  }
  for (std::string& c : cells) c = trimmed(c);
  return cells;
}

std::map<std::string, AgsGroup> read_ags_groups(const std::vector<std::string>& lines) {
  std::map<std::string, AgsGroup> groups;
  AgsGroup* group = nullptr;
  for (std::size_t k = 0; k < lines.size(); ++k) {
    if (lines[k].empty()) continue;
    std::vector<std::string> cells = csv_cells(lines[k]);
    if (cells[0] == "GROUP" && cells.size() > 1) {
      group = &groups[cells[1]];
    } else if (!group) {
      refuse(k, "un groupe AGS (« GROUP ») est attendu");
    } else if (cells[0] == "HEADING") {
      for (std::size_t i = 1; i < cells.size(); ++i) group->headings[cells[i]] = i;
    } else if (cells[0] == "UNIT") {
      group->units = std::move(cells);
    } else if (cells[0] == "DATA") {
      group->rows.push_back({k, std::move(cells)});
    }
  }
  return groups;
}

struct AgsPush {
  std::string location, number;
  ConePenetrationTest test;
  UncorrectedReadings uncorrected;
};

void add_ags_location(ConePenetrationTest& t, const std::map<std::string, AgsGroup>& groups, const std::string& location) {
  const auto it = groups.find("LOCA");
  if (it == groups.end()) return;
  for (const AgsGroup::Row& r : it->second.rows) {
    if (it->second.text(r, "LOCA_ID") != location) continue;
    t.x = it->second.value(r, "LOCA_NATE"), t.y = it->second.value(r, "LOCA_NATN"), t.ground_level = it->second.value(r, "LOCA_GL");
  }
}

void add_ags_cone(ConePenetrationTest& t, const std::map<std::string, AgsGroup>& groups, const AgsPush& push) {
  const auto it = groups.find("SCPG");
  if (it == groups.end()) return;
  for (const AgsGroup::Row& r : it->second.rows) {
    if (it->second.text(r, "LOCA_ID") != push.location || it->second.text(r, "SCPG_TESN") != push.number) continue;
    if (const auto a = it->second.value(r, "SCPG_CAR"); a && *a > 0 && *a <= 1) t.area_ratio = a;
    if (const auto w = it->second.value(r, "SCPG_WAT"))
      t.notes.push_back("Nappe notée " + metres(*w) + " dans le fichier (SCPG_WAT), non reprise : le format ne dit pas si c'est une cote ou une profondeur.");
  }
}

std::vector<AgsPush> read_ags_pushes(const std::map<std::string, AgsGroup>& groups) {
  const auto it = groups.find("SCPT");
  if (it == groups.end() || it->second.rows.empty()) refuse("le fichier AGS ne contient aucune mesure au cône (groupe SCPT)");
  const AgsGroup& g = it->second;
  for (const char* heading : {"LOCA_ID", "SCPT_DPTH", "SCPT_RES"})
    if (!g.headings.count(heading)) refuse(std::string("la colonne ") + heading + " du groupe SCPT manque");
  const double q_unit = g.stress_unit("SCPT_RES"), f_unit = g.stress_unit("SCPT_FRES"), u_unit = g.stress_unit("SCPT_PWP2"), t_unit = g.stress_unit("SCPT_QT");
  std::vector<AgsPush> pushes;
  std::vector<std::vector<double>> given;
  std::map<std::pair<std::string, std::string>, std::size_t> index;
  for (const AgsGroup::Row& r : g.rows) {
    const std::string location = g.text(r, "LOCA_ID"), test = g.text(r, "SCPG_TESN");
    const auto [at, added] = index.try_emplace({location, test}, pushes.size());
    if (added) pushes.push_back({location, test, {}, {}}), given.emplace_back();
    ConePenetrationTest& t = pushes[at->second].test;
    const auto z = g.value(r, "SCPT_DPTH");
    const double q = g.stress(r, "SCPT_RES", q_unit);
    if (!z || !std::isfinite(q) || *z < 0 || (!t.depth.empty() && *z <= t.depth.back() + kSameDepth)) continue;
    t.depth.push_back(*z);
    t.q_c.push_back(q);
    t.f_s.push_back(g.stress(r, "SCPT_FRES", f_unit));
    t.u_2.push_back(g.stress(r, "SCPT_PWP2", u_unit));
    given[at->second].push_back(g.stress(r, "SCPT_QT", t_unit));
  }
  for (std::size_t p = 0; p < pushes.size(); ++p) {
    add_ags_location(pushes[p].test, groups, pushes[p].location);
    add_ags_cone(pushes[p].test, groups, pushes[p]);
    pushes[p].uncorrected = fill_corrected_resistance(pushes[p].test, given[p]);
  }
  std::erase_if(pushes, [](const AgsPush& p) { return p.test.depth.empty(); });
  if (pushes.empty()) refuse("aucune mesure de la résistance au cône");
  return pushes;
}

void append_push(ConePenetrationTest& t, const ConePenetrationTest& next) {
  for (auto field : {&ConePenetrationTest::depth, &ConePenetrationTest::q_c, &ConePenetrationTest::q_t, &ConePenetrationTest::f_s, &ConePenetrationTest::u_2})
    (t.*field).insert((t.*field).end(), (next.*field).begin(), (next.*field).end());
  if (t.area_ratio != next.area_ratio) t.area_ratio.reset();
  for (const std::string& note : next.notes)
    if (std::find(t.notes.begin(), t.notes.end(), note) == t.notes.end()) t.notes.push_back(note);
}

std::vector<ConePenetrationTest> read_ags(const std::vector<std::string>& lines) {
  std::vector<AgsPush> pushes = read_ags_pushes(read_ags_groups(lines));
  std::vector<ConePenetrationTest> tests;
  for (std::size_t first = 0; first < pushes.size();) {
    std::size_t last = first + 1;
    while (last < pushes.size() && pushes[last].location == pushes[first].location) ++last;
    std::stable_sort(pushes.begin() + long(first), pushes.begin() + long(last), [](const AgsPush& a, const AgsPush& b) { return a.test.depth.front() < b.test.depth.front(); });
    bool successive = true;
    UncorrectedReadings uncorrected;
    for (std::size_t p = first + 1; p < last; ++p) successive = successive && pushes[p].test.depth.front() > pushes[p - 1].test.depth.back() + kSameDepth;
    for (std::size_t p = first; p < last; ++p) {
      ConePenetrationTest& t = pushes[p].test;
      t.name = pushes[p].location + (successive || pushes[p].number.empty() ? "" : " " + pushes[p].number);
      if (successive && p > first) {
        append_push(tests.back(), t);
        uncorrected.add(pushes[p].uncorrected);
      } else {
        if (p > first) note(tests.back(), uncorrected);
        tests.push_back(std::move(t));
        uncorrected = pushes[p].uncorrected;
      }
    }
    note(tests.back(), uncorrected);
    if (successive && last - first > 1)
      tests.back().notes.push_back(std::to_string(last - first) + " enfoncements successifs réunis ; aucune mesure entre eux.");
    first = last;
  }
  return tests;
}

}

bool ConePenetrationTest::has_friction() const {
  return std::any_of(f_s.begin(), f_s.end(), [](double v) { return std::isfinite(v); });
}

bool ConePenetrationTest::has_pore_pressure() const {
  return std::any_of(u_2.begin(), u_2.end(), [](double v) { return std::isfinite(v); });
}

std::vector<ConePenetrationTest> read_cone_penetration_tests(std::string_view content) {
  const std::vector<std::string> lines = lines_of(content);
  const auto first = std::find_if(lines.begin(), lines.end(), [](const std::string& l) { return !l.empty(); });
  if (first == lines.end()) refuse("le fichier est vide");
  if (first->starts_with('#')) return {read_gef(lines)};
  if (first->starts_with("\"GROUP\"") || first->starts_with("GROUP,")) return read_ags(lines);
  if (first->starts_with("\"**")) refuse("format AGS 3 : seul le format AGS 4 est lu");
  refuse("format non reconnu : un fichier GEF (« #GEFID = … ») ou AGS 4 (« \"GROUP\",… ») est attendu");
}

void check_cone_penetration_test(const ConePenetrationTest& t) {
  const std::size_t n = t.depth.size();
  if (n == 0) refuse("aucune mesure");
  if (t.q_c.size() != n || t.q_t.size() != n || t.f_s.size() != n || t.u_2.size() != n) refuse("autant de valeurs que de profondeurs sont attendues");
  if (t.area_ratio && !(*t.area_ratio > 0 && *t.area_ratio <= 1)) refuse("rapport d'aire du cône entre 0 et 1 attendu");
  for (std::size_t i = 0; i < n; ++i) {
    const std::string which = " (mesure " + std::to_string(i + 1) + ")";
    if (!std::isfinite(t.depth[i]) || t.depth[i] < 0) refuse("profondeur positive attendue" + which);
    if (i > 0 && !(t.depth[i] > t.depth[i - 1])) refuse("profondeurs strictement croissantes attendues" + which);
    if (!std::isfinite(t.q_c[i]) || !std::isfinite(t.q_t[i])) refuse("résistance au cône attendue" + which);
  }
}

}
