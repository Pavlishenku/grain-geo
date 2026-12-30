#include "grain/geo/motion_record.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <tuple>
#include <utility>

#include "grain/core.h"

namespace grain::geo {

namespace {

using Quantity = ImposedMotion::Quantity;

constexpr double kCentimetre = 1e-2;
constexpr double kUniformStep = 1e-2;
constexpr std::size_t kAt2Header = 4, kAt2TitleLine = 1, kAt2UnitLine = 2, kAt2CountLine = 3;
constexpr std::size_t kSmcText = 11, kSmcIntegerLines = 6, kSmcIntegersPerLine = 8, kSmcRealLines = 10, kSmcRealsPerLine = 5;
constexpr std::size_t kSmcIntegerWidth = 10, kSmcRealWidth = 15, kSmcValueWidth = 10, kSmcValuesPerLine = 8;
constexpr std::size_t kSmcComments = 16, kSmcCount = 17, kSmcUndefined = 1, kSmcRate = 2;
constexpr std::size_t kSmcEventLine = 3, kSmcEventColumn = 26;

[[noreturn]] void refuse(const std::string& message) { throw Error("accélérogramme : " + message); }
[[noreturn]] void refuse(std::size_t line, const std::string& message) { refuse("ligne " + std::to_string(line + 1) + " : " + message); }

std::vector<std::string> lines_of(const std::string& content) {
  std::vector<std::string> lines(1);
  for (std::size_t i = 0; i < content.size(); ++i) {
    if (content[i] == '\n' || content[i] == '\r') {
      if (content[i] == '\r' && i + 1 < content.size() && content[i + 1] == '\n') ++i;
      lines.emplace_back();
    } else {
      lines.back() += content[i];
    }
  }
  while (!lines.empty() && lines.back().find_first_not_of(" \t") == std::string::npos) lines.pop_back();
  return lines;
}

std::string trimmed(const std::string& s) {
  const auto a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
  return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

std::string upper(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::toupper(c)); });
  return s;
}

std::optional<double> number(std::string s) {
  s = trimmed(s);
  std::replace(s.begin(), s.end(), 'D', 'E');
  std::replace(s.begin(), s.end(), 'd', 'e');
  const char* first = s.data();
  if (!s.empty() && s[0] == '+') ++first;
  double v = 0;
  const auto [end, error] = std::from_chars(first, s.data() + s.size(), v);
  if (first == s.data() + s.size() || error != std::errc() || end != s.data() + s.size() || !std::isfinite(v)) return std::nullopt;
  return v;
}

std::optional<std::vector<double>> numbers(const std::string& line) {
  std::vector<double> out;
  std::string word;
  for (std::size_t i = 0; i <= line.size(); ++i) {
    if (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i])) && line[i] != ';') {
      word += line[i];
      continue;
    }
    if (word.empty()) continue;
    const auto v = number(word);
    if (!v) return std::nullopt;
    out.push_back(*v);
    word.clear();
  }
  return out;
}

void set_step(MotionRecord& r, double dt, std::size_t count) {
  r.time_step = dt;
  r.times.resize(count);
  for (std::size_t k = 0; k < count; ++k) r.times[k] = double(k) * dt;
}

void set_times(MotionRecord& r, const std::vector<double>& times) {
  if (times.size() < 2) refuse("au moins deux instants sont attendus");
  r.times.clear();
  for (std::size_t k = 0; k < times.size(); ++k) {
    if (k > 0 && !(times[k] > times[k - 1])) refuse("les instants ne sont pas strictement croissants (valeur " + std::to_string(k + 1) + ")");
    r.times.push_back(times[k] - times[0]);
  }
  const double dt = r.times.back() / double(times.size() - 1);
  for (std::size_t k = 0; k < r.times.size(); ++k)
    if (std::abs(r.times[k] - double(k) * dt) > kUniformStep * dt) return;
  set_step(r, dt, times.size());
}

double at2_unit(const std::string& line, Quantity& quantity) {
  const std::string text = upper(line);
  const auto at = text.find("UNITS OF");
  if (at == std::string::npos) refuse(kAt2UnitLine, "l'unité des valeurs est attendue (« … IN UNITS OF G »)");
  std::string unit;
  for (char c : text.substr(at + std::string("UNITS OF").size())) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '/')
      unit += c;
    else if (!unit.empty())
      break;
  }
  if (text.find("VEL") != std::string::npos && unit == "CM/S") return quantity = Quantity::Velocity, kCentimetre;
  if (text.find("DISP") != std::string::npos && unit == "CM") return quantity = Quantity::Displacement, kCentimetre;
  if (text.find("ACC") != std::string::npos) {
    quantity = Quantity::Acceleration;
    if (unit == "G") return grain::kGravity;
    if (unit == "CM/S/S" || unit == "CM/S2" || unit == "CM/SEC/SEC") return kCentimetre;
    if (unit == "M/S/S" || unit == "M/S2") return 1;
  }
  refuse(kAt2UnitLine, "unité inconnue : « " + unit + " »");
}

std::pair<std::size_t, double> at2_count(const std::string& line) {
  std::vector<double> found;
  std::string word;
  for (std::size_t i = 0; i <= line.size(); ++i) {
    const char c = i < line.size() ? line[i] : ' ';
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '-' || c == '+') {
      word += c;
      continue;
    }
    if (const auto v = number(word)) found.push_back(*v);
    word.clear();
  }
  if (found.size() < 2 || !(found[0] >= 2) || found[0] != std::floor(found[0]) || !(found[1] > 0))
    refuse(kAt2CountLine, "le nombre de valeurs et le pas de temps sont attendus (NPTS, DT)");
  return {static_cast<std::size_t>(found[0]), found[1]};
}

MotionRecord read_at2(const std::vector<std::string>& lines) {
  MotionRecord r;
  r.format = RecordFormat::At2;
  r.title = trimmed(lines[kAt2TitleLine]);
  const double unit = at2_unit(lines[kAt2UnitLine], r.quantity);
  const auto [count, dt] = at2_count(lines[kAt2CountLine]);
  for (std::size_t i = kAt2Header; i < lines.size(); ++i) {
    const auto row = numbers(lines[i]);
    if (!row) refuse(i, "une valeur n'est pas un nombre");
    for (double v : *row) r.values.push_back(v * unit);
  }
  if (r.values.size() != count)
    refuse(std::to_string(count) + " valeurs annoncées par l'en-tête, " + std::to_string(r.values.size()) + " lues");
  set_step(r, dt, count);
  return r;
}

std::vector<double> fields(const std::vector<std::string>& lines, std::size_t at, std::size_t per_line, std::size_t width) {
  std::vector<double> out;
  const std::string& line = lines[at];
  for (std::size_t k = 0; k < per_line && k * width < line.size(); ++k) {
    const std::string field = line.substr(k * width, width);
    if (trimmed(field).empty()) break;
    const auto v = number(field);
    if (!v) refuse(at, "« " + trimmed(field) + " » n'est pas un nombre");
    out.push_back(*v);
  }
  return out;
}

std::vector<double> smc_block(const std::vector<std::string>& lines, std::size_t from, std::size_t count, std::size_t per_line,
                              std::size_t width) {
  std::vector<double> out;
  for (std::size_t i = from; i < from + count; ++i) {
    const auto row = fields(lines, i, per_line, width);
    if (row.size() != per_line) refuse(i, "en-tête SMC incomplet : " + std::to_string(per_line) + " nombres attendus");
    out.insert(out.end(), row.begin(), row.end());
  }
  return out;
}

std::pair<Quantity, double> smc_quantity(char type) {
  switch (type) {
    case '0':
    case '1':
    case '2': return {Quantity::Acceleration, kCentimetre};
    case '3': return {Quantity::Velocity, kCentimetre};
    case '4': return {Quantity::Displacement, kCentimetre};
    default: refuse(0, "ce fichier SMC contient un spectre, non une série dans le temps");
  }
}

MotionRecord read_smc(const std::vector<std::string>& lines) {
  MotionRecord r;
  r.format = RecordFormat::Smc;
  double unit = 1;
  std::tie(r.quantity, unit) = smc_quantity(lines[0][0]);
  if (lines[kSmcEventLine].size() > kSmcEventColumn) r.title = trimmed(lines[kSmcEventLine].substr(kSmcEventColumn));
  constexpr std::size_t kReals = kSmcText + kSmcIntegerLines, kComments = kReals + kSmcRealLines;
  const auto integers = smc_block(lines, kSmcText, kSmcIntegerLines, kSmcIntegersPerLine, kSmcIntegerWidth);
  const auto reals = smc_block(lines, kReals, kSmcRealLines, kSmcRealsPerLine, kSmcRealWidth);
  const double count = integers[kSmcCount - 1], rate = reals[kSmcRate - 1];
  if (!(count >= 2)) refuse("le nombre de valeurs de l'en-tête SMC est absent");
  std::size_t at = kComments;
  while (at < lines.size() && !lines[at].empty() && lines[at][0] == '|') ++at;
  if (at == kComments && integers[kSmcComments - 1] > 0) at += static_cast<std::size_t>(integers[kSmcComments - 1]);
  std::vector<double> values;
  for (; at < lines.size() && values.size() < std::size_t(count); ++at) {
    const auto row = fields(lines, at, kSmcValuesPerLine, kSmcValueWidth);
    values.insert(values.end(), row.begin(), row.end());
  }
  if (values.size() < std::size_t(count))
    refuse(std::to_string(std::size_t(count)) + " valeurs annoncées par l'en-tête, " + std::to_string(values.size()) + " lues");
  values.resize(std::size_t(count));
  if (rate > 0 && rate < reals[kSmcUndefined - 1]) {
    for (double v : values) r.values.push_back(v * unit);
    set_step(r, 1 / rate, values.size());
    return r;
  }
  std::vector<double> times;
  for (std::size_t k = 0; k + 1 < values.size(); k += 2) times.push_back(values[k]), r.values.push_back(values[k + 1] * unit);
  set_times(r, times);
  return r;
}

enum class Comma { Absent, Separator, DecimalMark, Ambiguous };

std::vector<std::string> words_of(const std::string& line) {
  std::vector<std::string> out(1);
  for (char c : line) {
    if (std::isspace(static_cast<unsigned char>(c)) || c == ';')
      out.emplace_back();
    else
      out.back() += c;
  }
  for (std::string& w : out)
    if (!w.empty() && w.back() == ',') w.pop_back();
  std::erase_if(out, [](const std::string& w) { return w.empty(); });
  return out;
}

Comma comma_of(const std::vector<std::string>& lines) {
  Comma found = Comma::Absent;
  for (const std::string& line : lines) {
    if (line.find_first_of("0123456789") == std::string::npos) continue;
    const auto words = words_of(line);
    for (const std::string& w : words) {
      const auto comma = w.find(',');
      if (comma == std::string::npos || !number(w.substr(0, comma)) || !number(w.substr(comma + 1))) continue;
      if (words.size() > 1) return Comma::DecimalMark;
      if (w.find('.') != std::string::npos) return Comma::Separator;
      found = Comma::Ambiguous;
    }
  }
  return found;
}

MotionRecord read_columns(const std::vector<std::string>& lines, const ColumnOptions& o) {
  if (!(std::isfinite(o.unit) && o.unit != 0)) refuse("l'unité des valeurs doit être un nombre non nul");
  MotionRecord r;
  r.quantity = o.quantity;
  const Comma comma = comma_of(lines);
  if (comma == Comma::Ambiguous)
    refuse("la virgule peut être un signe décimal ou une séparation : séparez les colonnes par un point-virgule, ou écrivez les nombres avec "
           "un point");
  const auto read = [&](std::string line) {
    if (comma == Comma::Separator) std::replace(line.begin(), line.end(), ',', ';');
    std::string words;
    for (std::string w : words_of(line)) {
      if (comma == Comma::DecimalMark) std::replace(w.begin(), w.end(), ',', '.');
      words += w + " ";
    }
    return numbers(words);
  };
  std::vector<std::vector<double>> rows;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    const auto row = read(lines[i]);
    if (row && row->empty()) continue;
    if (!row) {
      if (rows.empty()) continue;
      refuse(i, "un nombre est attendu");
    }
    if (!rows.empty() && row->size() != rows[0].size()) refuse(i, std::to_string(rows[0].size()) + " colonne(s) attendue(s)");
    if (row->size() > 2) refuse(i, "une ou deux colonnes sont attendues : (temps,) valeur");
    rows.push_back(*row);
  }
  if (rows.size() < 2) refuse("au moins deux lignes de nombres sont attendues");
  std::vector<double> times;
  for (const auto& row : rows) {
    if (row.size() == 2) times.push_back(row[0]);
    r.values.push_back(row.back() * o.unit);
  }
  if (!times.empty()) {
    set_times(r, times);
    return r;
  }
  if (!o.time_step || !(*o.time_step > 0) || !std::isfinite(*o.time_step))
    refuse("un fichier d'une seule colonne demande le pas de temps");
  set_step(r, *o.time_step, r.values.size());
  return r;
}

bool is_at2(const std::vector<std::string>& lines) {
  return lines.size() > kAt2Header && upper(lines[kAt2UnitLine]).find("UNITS OF") != std::string::npos &&
         upper(lines[kAt2CountLine]).find("NPTS") != std::string::npos;
}
bool is_smc(const std::vector<std::string>& lines) {
  if (lines.size() <= kSmcText + kSmcIntegerLines + kSmcRealLines || lines[0].size() < 3 || lines[1].empty()) return false;
  return lines[0][0] >= '0' && lines[0][0] <= '6' && lines[0][1] == ' ' && lines[1][0] == '*';
}

}

MotionRecord read_motion_record(const std::string& content, const ColumnOptions& options) {
  const std::vector<std::string> lines = lines_of(content);
  if (is_at2(lines)) return read_at2(lines);
  if (is_smc(lines)) return read_smc(lines);
  return read_columns(lines, options);
}

}
