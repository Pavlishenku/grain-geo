#include "grain/geo/calculation_journal.h"

#include <algorithm>
#include <cstdio>

#include "grain/geo/project.h"

namespace grain::geo {

namespace {

constexpr double kSecondsPerDay = 86400, kSecondsPerMinute = 60, kSecondsPerHour = 3600;

std::string number(const char* format, double v) {
  char buf[48];
  std::snprintf(buf, sizeof buf, format, v);
  std::string s = buf;
  std::replace(s.begin(), s.end(), '.', ',');
  return s;
}
std::string number(double v) { return number("%.4g", v); }

std::string clock_duration(double seconds) {
  if (seconds < kSecondsPerMinute) return number("%.2f", seconds) + " s";
  const auto whole = static_cast<long long>(seconds);
  const auto hours = whole / static_cast<long long>(kSecondsPerHour), minutes = whole / 60 % 60;
  return (hours > 0 ? std::to_string(hours) + " h " : "") + std::to_string(minutes) + " min " + std::to_string(whole % 60) + " s";
}

std::string date(std::int64_t unix_time) {
  const std::chrono::sys_seconds t{std::chrono::seconds(unix_time)};
  const auto day = std::chrono::floor<std::chrono::days>(t);
  const std::chrono::year_month_day d(day);
  const std::chrono::hh_mm_ss h(t - day);
  char buf[48];
  std::snprintf(buf, sizeof buf, "%04d-%02u-%02u %02d:%02d:%02d UTC", int(d.year()), unsigned(d.month()), unsigned(d.day()),
                int(h.hours().count()), int(h.minutes().count()), int(h.seconds().count()));
  return buf;
}

std::string phase_type_name(Phase::Type t) {
  using T = Phase::Type;
  switch (t) {
    case T::K0Procedure: return "procédure K0";
    case T::GravityLoading: return "chargement par la gravité";
    case T::Plastic: return "calcul plastique";
    case T::Safety: return "sécurité";
    case T::Consolidation: return "consolidation";
    case T::FullyCoupled: return "couplage écoulement-déformation";
    case T::Dynamic: return "dynamique";
    case T::Modal: return "analyse modale";
    case T::Thermal: return "thermique";
  }
  return {};
}

int nodes_per_element(const Mesh& mesh) { return mesh.elements.empty() ? 0 : static_cast<int>(mesh.elements[0].size()); }

std::string column(const std::string& s, int width, bool left = false) {
  const auto shown = std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; });
  const std::string blank(static_cast<std::size_t>(std::max<long>(0, width - static_cast<long>(shown))), ' ');
  return left ? s + blank : blank + s;
}

std::string trial_line(const StepTrial& t, int number_of, int step, bool safety) {
  std::string kind = t.arc_length ? "longueur d'arc" : t.time_increment > 0 ? "temps" : safety ? "réduction" : "charge";
  if (t.second_try) kind += ", reprise";
  return column(std::to_string(number_of), 6) + column(t.outcome == StepTrial::Outcome::Accepted ? std::to_string(step) : "-", 7) + "  " +
         column(kind, 24, true) + column(number(t.start), 11) + column(number(t.increment), 13) +
         column(t.time_increment > 0 ? number(t.time_increment / kSecondsPerDay) : "-", 13) + column(std::to_string(t.iterations), 7) +
         column(t.errors.empty() ? "-" : number("%.2e", t.errors.back()), 12) + column(number("%.3f", t.duration), 12) + "  " +
         trial_outcome_name(t.outcome) + "\n";
}

std::string trials_table(const std::vector<StepTrial>& trials, bool safety) {
  std::string out = column("essai", 6) + column("étape", 7) + "  " + column("conduite", 24, true) +
                    column(safety ? "ΣMsf" : "ΣMstage", 11) + column("accroiss.", 13) + column("durée (j)", 13) + column("itér.", 7) +
                    column("erreur", 12) + column("calcul (s)", 12) + "  issue\n";
  int step = 0, count = 0;
  for (const StepTrial& t : trials) {
    if (t.outcome == StepTrial::Outcome::Accepted) ++step;
    out += trial_line(t, ++count, step, safety);
  }
  return out;
}

std::string phase_text(const Project& project, std::size_t i, const PhaseResult& r) {
  const Phase& ph = project.phases[i];
  const PhaseJournal& j = r.journal;
  std::string out = "\nPhase " + std::to_string(i) + " « " + ph.name + " » : " + phase_type_name(ph.type);
  if (ph.parent >= 0) out += ", à la suite de la phase " + std::to_string(ph.parent);
  out += "\n";
  if (!j.calculated) return out + "  non calculée : " + r.message + "\n";
  out += "  début : " + date(j.started) + " ; durée du calcul : " + clock_duration(j.duration) + "\n";
  out += "  réglages : tolérance " + number(j.tolerance) + (j.local_error ? ", erreurs locales contrôlées" : ", erreurs locales non contrôlées") + ", " +
         std::to_string(j.max_steps) + " étapes et " + std::to_string(j.max_iterations) + " itérations au plus, premier pas " + number(j.first_step) +
         " ; " + std::to_string(j.threads) + " fil(s) d'exécution\n";
  out += "  inconnues libres : " + std::to_string(j.unknowns) + "\n";
  const auto refused = std::count_if(j.trials.begin(), j.trials.end(), [](const StepTrial& t) { return t.outcome != StepTrial::Outcome::Accepted; });
  out += std::string("  résultat : ") + (r.completed ? "terminée" : "non terminée") + ", ΣMstage = " + number(r.sum_m_stage) +
         (ph.type == Phase::Type::Safety ? ", ΣMsf = " + number(r.sum_msf) : "") + ", " + std::to_string(r.steps) + " étape(s), " +
         std::to_string(r.iterations) + " itération(s), " + std::to_string(refused) + " essai(s) refusé(s)\n";
  if (!r.completed && !r.message.empty()) out += "  arrêt : " + r.message + "\n";
  for (const std::string& w : j.warnings) out += "  avertissement : " + w + "\n";
  if (!j.trials.empty()) out += trials_table(j.trials, ph.type == Phase::Type::Safety);
  return out;
}

}

void JournalRecorder::begin(StepTrial trial) {
  journal_.trials.push_back(std::move(trial));
  begun_ = Clock::now();
}

void JournalRecorder::iteration(double error) {
  StepTrial& t = journal_.trials.back();
  t.errors.push_back(error);
  t.iterations = static_cast<int>(t.errors.size());
}

void JournalRecorder::iterations(int count) { journal_.trials.back().iterations = count; }

void JournalRecorder::end(bool converged, double increment) {
  StepTrial& t = journal_.trials.back();
  t.duration = std::chrono::duration<double>(Clock::now() - begun_).count();
  t.outcome = converged ? StepTrial::Outcome::TooLong : StepTrial::Outcome::NotConverged;
  t.increment = increment;
}

void JournalRecorder::outcome(StepTrial::Outcome o) { journal_.trials.back().outcome = o; }

void JournalRecorder::discard() { journal_.trials.pop_back(); }

std::vector<std::string> journal_warnings(const Phase& phase, const RunOptions& options, const PhaseResult& result) {
  using T = Phase::Type;
  std::vector<std::string> out;
  if (result.completed && !result.message.empty()) out.push_back(result.message);
  if (phase.type == T::K0Procedure || phase.type == T::Modal || phase.type == T::Thermal) return out;
  const double usual = RunOptions{}.tolerance;
  if (options.tolerance > usual)
    out.push_back("tolérance de " + number(100 * options.tolerance) + " %, plus large que celle d'usage (" + number(100 * usual) + " %)");
  if (!options.local_error && phase.type != T::Dynamic) out.push_back("erreurs locales aux points de contrainte non contrôlées");
  if (phase.control.graded_tolerance) out.push_back("tolérance élargie en début de phase, resserrée à la fin");
  return out;
}

std::string trial_outcome_name(StepTrial::Outcome o) {
  using O = StepTrial::Outcome;
  switch (o) {
    case O::Accepted: return "accepté";
    case O::NotConverged: return "sans équilibre";
    case O::TooLong: return "trop long";
    case O::TurnsBack: return "retour en arrière";
    case O::Recalculated: return "repris avec les températures";
  }
  return {};
}

std::string journal_text(const Project& project, const Results& results) {
  double duration = 0;
  for (const PhaseResult& r : results.phases) duration += r.journal.duration;
  std::string out = "Journal de calcul - Grain " GRAIN_VERSION "\n";
  if (!results.phases.empty() && results.phases[0].journal.calculated) out += "début : " + date(results.phases[0].journal.started) + "\n";
  out += "durée des phases : " + clock_duration(duration) + "\n";
  out += std::string("modèle : ") + (project.axisymmetric ? "axisymétrique" : "déformations planes") + ", " +
         std::to_string(project.mesh.elements.size()) + " éléments à " + std::to_string(nodes_per_element(project.mesh)) + " nœuds, " +
         std::to_string(project.mesh.nodes.size()) + " nœuds, " + std::to_string(project.materials.size()) + " matériau(x), " +
         std::to_string(project.phases.size()) + " phase(s)\n";
  for (std::size_t i = 0; i < results.phases.size(); ++i) out += phase_text(project, i, results.phases[i]);
  return out;
}

}
