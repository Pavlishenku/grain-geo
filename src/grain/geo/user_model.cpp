#include "grain/geo/user_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>

#include "grain/core.h"
#include "grain/geo/shared_library.h"
#include "grain/geo/udsm.h"

namespace grain::geo {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr int kMessageSize = 512;
constexpr int kTextSize = 256;
constexpr int kMaxModels = 1000;
constexpr int kMaxStates = 100000;
constexpr double kKilo = 1e3, kDay = 86400;
constexpr int kPlaxisParameters = 50;
constexpr int kVoigt = 6;
constexpr std::size_t kMaxLaws = 256;

using Stress6 = std::array<double, kVoigt>;
using Matrix6 = std::array<double, kVoigt * kVoigt>;

Stress6 six(const Eigen::Vector4d& v) { return {v(0), v(1), v(2), v(3), 0, 0}; }

}

struct UserLaw::Arguments {
  explicit Arguments(const UserPoint& point) : at(point) {}
  const UserPoint& at;
  Stress6 sigma{};
  std::vector<double> state;
  Strain4 strain = Strain4::Zero();
  double time = 0;
  int step = 0;
  UserIncrement increment;
  Stress6 new_sigma{};
  std::vector<double> new_state;
};

struct UserLaw::Results {
  Stress6 sigma{kNaN, kNaN, kNaN, kNaN, 0, 0};
  std::vector<double> state;
  Matrix6 D{};
  double p_excess = kNaN, water = kNaN;
  int status = 0;
  bool refused = false;
  std::string message;
};

namespace {

struct Library {
  explicit Library(const std::string& path) : file(path) {}
  SharedLibrary file;
  std::mutex one_at_a_time;
};

std::string text_of(const std::array<char, kTextSize>& buffer) {
  const auto end = std::find(buffer.begin(), buffer.end(), '\0');
  std::string s(buffer.begin(), end);
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

std::string short_string(const std::array<char, kTextSize>& buffer) {
  const auto length = static_cast<std::size_t>(static_cast<unsigned char>(buffer[0]));
  const auto end = static_cast<std::size_t>(std::find(buffer.begin(), buffer.end(), '\0') - buffer.begin());
  const bool counted = length > 0 && (length < ' ' || end == length + 1);
  std::array<char, kTextSize> plain{};
  if (counted)
    std::copy_n(buffer.begin() + 1, std::min(length, buffer.size() - 1), plain.begin());
  else
    std::copy_n(buffer.begin(), buffer.size() - 1, plain.begin());
  return text_of(plain);
}

UserModelDescription described(GrainUdsmDescribe describe, int model) {
  UserModelDescription out;
  if (!describe) return out;
  const auto text = [&](int item, int index) {
    std::array<char, kTextSize> buffer{};
    describe(model, item, index, buffer.data(), kTextSize - 1);
    return text_of(buffer);
  };
  out.name = text(GRAIN_UDSM_MODEL_NAME, 0);
  const int parameters = std::clamp(describe(model, GRAIN_UDSM_PARAMETER_COUNT, 0, nullptr, 0), 0, kMaxModels);
  for (int i = 1; i <= parameters; ++i)
    out.parameters.push_back({text(GRAIN_UDSM_PARAMETER_NAME, i), text(GRAIN_UDSM_PARAMETER_UNIT, i)});
  return out;
}

std::optional<int> grain_models(const SharedLibrary& file) {
  const auto describe = file.function<GrainUdsmDescribe>("udsm_describe");
  return describe ? std::optional(describe(0, GRAIN_UDSM_MODEL_COUNT, 0, nullptr, 0)) : std::nullopt;
}

class GrainLaw : public UserLaw {
 public:
  GrainLaw(std::shared_ptr<Library> library, const UserModel& m)
      : library_(std::move(library)), model_(m.number), parameters_(m.parameters),
        udsm_(library_->file.function<GrainUdsm>("udsm")),
        describe_(library_->file.function<GrainUdsmDescribe>("udsm_describe")) {
    require(udsm_ != nullptr, "la fonction « udsm » manque");
    UserModelDescription d = described(describe_, model_);
    const UserPoint nowhere;
    const auto number = [&](int task) {
      const Results r = locked(task, Arguments(nowhere));
      require(!r.refused, "modèle " + std::to_string(model_) + " refusé" + (r.message.empty() ? "" : " : " + r.message));
      return r.status;
    };
    const int attributes = number(GRAIN_UDSM_ATTRIBUTES), states = number(GRAIN_UDSM_STATE_COUNT);
    require(states >= 0 && states <= kMaxStates, "nombre de variables d'état hors limites (" + std::to_string(states) + ")");
    d.time_dependent = attributes & GRAIN_UDSM_TIME_DEPENDENT;
    d.tangent = attributes & GRAIN_UDSM_HAS_TANGENT;
    d.reentrant = attributes & GRAIN_UDSM_REENTRANT;
    d.reduces_strength = attributes & GRAIN_UDSM_REDUCES;
    for (int i = 1; i <= states; ++i) d.state.push_back(state_quantity(i));
    describe(std::move(d), states);
  }

 private:
  UserModelDescription::Quantity state_quantity(int index) const {
    if (!describe_) return {};
    const auto text = [&](int item) {
      std::array<char, kTextSize> buffer{};
      describe_(model_, item, index, buffer.data(), kTextSize - 1);
      return text_of(buffer);
    };
    return {text(GRAIN_UDSM_STATE_NAME), text(GRAIN_UDSM_STATE_UNIT)};
  }

  Results call(int task, const Arguments& a) const override { return description().reentrant ? run(task, a) : locked(task, a); }
  Results locked(int task, const Arguments& a) const {
    const std::lock_guard<std::mutex> alone(library_->one_at_a_time);
    return run(task, a);
  }

  Results run(int task, const Arguments& a) const {
    std::array<char, kMessageSize> message{};
    GrainUdsmContext c{};
    c.size = static_cast<int>(sizeof c);
    c.model = model_;
    c.element = a.at.element, c.point = a.at.point, c.phase = a.at.phase;
    c.x = a.at.x, c.y = a.at.y;
    c.step = a.step + 1, c.iteration = a.increment.iteration;
    c.time = a.time;
    c.undrained = a.at.undrained;
    c.OCR = a.at.OCR, c.POP = a.at.POP;
    c.length = a.at.length;
    c.msf = a.at.msf;
    c.saturation = a.increment.saturation, c.suction = a.increment.suction;
    c.message = message.data(), c.message_size = kMessageSize - 1;
    Results r;
    r.sigma = a.new_sigma, r.state = a.new_state;
    r.state.resize(a.state.size());
    const Stress6 d_eps = six(a.increment.d_eps);
    r.refused = udsm_(task, &c, parameters_.data(), static_cast<int>(parameters_.size()), a.sigma.data(), a.state.data(),
                      static_cast<int>(a.state.size()), d_eps.data(), a.increment.dt, a.increment.p_excess, r.sigma.data(),
                      r.state.data(), r.D.data(), &r.p_excess, &r.water, &r.status) != 0;
    message.back() = '\0';
    r.message = message.data();
    return r;
  }

  std::shared_ptr<Library> library_;
  int model_;
  std::vector<double> parameters_;
  GrainUdsm udsm_;
  GrainUdsmDescribe describe_;
};

using UserMod = void (*)(int*, int*, int*, int*, int*, int*, int*, double*, double*, double*, double*, double*, double*, double*, double*,
                         double*, double*, double*, double*, double*, double*, double*, int*, int*, int*, int*, int*, int*, int*, int*, int*);
using PlaxisCount = void (*)(int*);
using PlaxisModelText = void (*)(int*, char*);
using PlaxisModelCount = void (*)(int*, int*);
using PlaxisItemText = void (*)(int*, int*, char*);

template <class Function>
Function plaxis_function(const SharedLibrary& file, const std::string& name) {
  std::string lower = name;
  for (char& c : lower)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  for (const std::string& written : {name, lower, lower + "_"})
    if (const auto f = file.function<Function>(written.c_str())) return f;
  return nullptr;
}

std::optional<int> plaxis_models(const SharedLibrary& file) {
  const auto count = plaxis_function<PlaxisCount>(file, "GetModelCount");
  if (!count) return std::nullopt;
  int n = 0;
  count(&n);
  return n;
}

std::vector<UserModelDescription::Quantity> plaxis_quantities(const SharedLibrary& file, int model, const std::string& kind) {
  std::vector<UserModelDescription::Quantity> out;
  const auto count = plaxis_function<PlaxisModelCount>(file, "Get" + kind + "Count");
  if (!count) return out;
  int n = 0;
  count(&model, &n);
  const auto name = plaxis_function<PlaxisItemText>(file, "Get" + kind + "Name");
  const auto unit = plaxis_function<PlaxisItemText>(file, "Get" + kind + "Unit");
  for (int i = 1; i <= std::clamp(n, 0, kMaxStates); ++i) {
    const auto text = [&](PlaxisItemText of) {
      std::array<char, kTextSize> buffer{};
      if (of) of(&model, &i, buffer.data());
      return short_string(buffer);
    };
    out.push_back({text(name), text(unit)});
  }
  return out;
}

class PlaxisLaw : public UserLaw {
 public:
  PlaxisLaw(std::shared_ptr<Library> library, const UserModel& m)
      : library_(std::move(library)), model_(m.number), user_mod_(plaxis_function<UserMod>(library_->file, "User_Mod")) {
    require(user_mod_ != nullptr, "la fonction « User_Mod » manque");
    require(m.parameters.size() <= parameters_.size(), "plus de 50 paramètres");
    std::copy(m.parameters.begin(), m.parameters.end(), parameters_.begin());
    UserModelDescription d;
    if (const auto name = plaxis_function<PlaxisModelText>(library_->file, "GetModelName")) {
      std::array<char, kTextSize> buffer{};
      name(&model_, buffer.data());
      d.name = short_string(buffer);
    }
    d.parameters = plaxis_quantities(library_->file, model_, "Param");
    d.state = plaxis_quantities(library_->file, model_, "StateVar");
    const UserPoint nowhere;
    const int states = call(GRAIN_UDSM_STATE_COUNT, Arguments(nowhere)).status;
    require(states >= 0 && states <= kMaxStates, "nombre de variables d'état hors limites (" + std::to_string(states) + ")");
    d.state.resize(static_cast<std::size_t>(states));
    d.time_dependent = call(GRAIN_UDSM_ATTRIBUTES, Arguments(nowhere)).status & GRAIN_UDSM_TIME_DEPENDENT;
    describe(std::move(d), states);
  }

 private:
  int water_task() const override { return GRAIN_UDSM_TANGENT; }

  Results call(int task, const Arguments& a) const override {
    int id = task, model = model_, undrained = a.at.undrained, step = a.step + 1, iteration = a.increment.iteration;
    int element = a.at.element, point = a.at.point;
    double x = a.at.x, y = a.at.y, z = 0, time = a.time / kDay, dt = a.increment.dt / kDay;
    std::array<double, kPlaxisParameters> props = parameters_;
    const double sat = a.increment.saturation, suction = a.increment.suction / kKilo;
    std::array<double, 20> sig0{0, 0, 0, 0, 0, 0, 0, 1, 1, sat, sat, suction, suction, a.at.msf, a.at.msf, sat};
    for (std::size_t i = 0; i < kVoigt; ++i) sig0[i] = a.sigma[i] / kKilo;
    double swp0 = -a.increment.p_excess / kKilo, swp = kNaN, bulk = 0;
    std::vector<double> state0 = a.state, state = a.state;
    state0.resize(std::max<std::size_t>(state0.size(), 1)), state.resize(state0.size());
    std::array<double, 12> d_eps{};
    for (int i = 0; i < 4; ++i)
      d_eps[static_cast<std::size_t>(i)] = a.increment.d_eps(i), d_eps[static_cast<std::size_t>(kVoigt + i)] = a.strain(i);
    Matrix6 D{};
    Stress6 sig{};
    int ipl = 0, states = 0, unsymmetric = 0, stress_dependent = 0, time_dependent = 0, tangent = 0, abort = 0;
    std::array<int, kTextSize> directory{};
    int directory_length = 0;
    {
      const std::lock_guard<std::mutex> alone(library_->one_at_a_time);
      user_mod_(&id, &model, &undrained, &step, &iteration, &element, &point, &x, &y, &z, &time, &dt, props.data(), sig0.data(), &swp0,
                state0.data(), d_eps.data(), D.data(), &bulk, sig.data(), &swp, state.data(), &ipl, &states, &unsymmetric,
                &stress_dependent, &time_dependent, &tangent, directory.data(), &directory_length, &abort);
    }
    Results r;
    r.state = task == GRAIN_UDSM_INITIALISE ? state0 : state;
    r.state.resize(a.state.size());
    for (std::size_t i = 0; i < kVoigt; ++i) r.sigma[i] = kKilo * sig[i];
    for (std::size_t i = 0; i < kVoigt; ++i)
      for (std::size_t j = 0; j < kVoigt; ++j) r.D[kVoigt * i + j] = kKilo * D[kVoigt * j + i];
    if (bulk > 0) r.water = kKilo * bulk;
    r.p_excess = -kKilo * swp;
    r.status = task == GRAIN_UDSM_STATE_COUNT  ? states
               : task == GRAIN_UDSM_ATTRIBUTES ? (time_dependent ? GRAIN_UDSM_TIME_DEPENDENT : 0)
               : abort                         ? GRAIN_UDSM_STOP
                                               : std::clamp(ipl, 0, static_cast<int>(GRAIN_UDSM_SHEAR_HARDENING));
    return r;
  }

  std::shared_ptr<Library> library_;
  int model_;
  std::array<double, kPlaxisParameters> parameters_{};
  UserMod user_mod_;
};

std::mutex registry_lock;
std::function<bool(const std::string&)> library_guard;

std::shared_ptr<Library> loaded(const std::string& path) {
  static std::map<std::string, std::shared_ptr<Library>> libraries;
  require(!path.empty(), "bibliothèque de lois non donnée");
  const std::string key = std::filesystem::absolute(utf8_path(path)).lexically_normal().string();
  const std::lock_guard<std::mutex> alone(registry_lock);
  if (const auto at = libraries.find(key); at != libraries.end()) return at->second;
  require(!library_guard || library_guard(path), "bibliothèque « " + path + " » : chargement non autorisé");
  return libraries[key] = std::make_shared<Library>(path);
}

std::shared_ptr<const UserLaw> law_of(const std::shared_ptr<Library>& library, const UserModel& m) {
  if (m.convention == UserConvention::Plaxis) return std::make_shared<PlaxisLaw>(library, m);
  return std::make_shared<GrainLaw>(library, m);
}

std::optional<int> count_of(const Library& library, UserConvention convention) {
  const std::optional<int> n = convention == UserConvention::Plaxis ? plaxis_models(library.file) : grain_models(library.file);
  require(!n || (*n >= 1 && *n <= kMaxModels), "nombre de modèles hors limites (" + std::to_string(n.value_or(0)) + ")");
  return n;
}

template <class Action>
auto naming(const std::string& library, Action action) {
  try {
    return action();
  } catch (const Error& e) {
    const std::string what = e.what();
    throw Error(what.starts_with("bibliothèque") ? what : "bibliothèque « " + library + " » : " + what);
  }
}

PlasticStatus point_status(int status) {
  switch (status) {
    case GRAIN_UDSM_ELASTIC_POINT: return PlasticStatus::Elastic;
    case GRAIN_UDSM_FAILURE: return PlasticStatus::MohrCoulomb;
    case GRAIN_UDSM_TENSION: return PlasticStatus::TensionCutOff;
    case GRAIN_UDSM_CAP:
    case GRAIN_UDSM_CAP_AND_SHEAR: return PlasticStatus::Cap;
    default: return PlasticStatus::ShearHardening;
  }
}

Tangent4 plane(const Matrix6& D) {
  Tangent4 out;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) out(i, j) = D[static_cast<std::size_t>(kVoigt * i + j)];
  return out;
}

Stress4 plane(const Stress6& s) { return {s[0], s[1], s[2], s[3]}; }

}

void UserLaw::describe(UserModelDescription description, int state_count) {
  description_ = std::move(description);
  state_count_ = state_count;
}

int UserLaw::water_task() const { return GRAIN_UDSM_ELASTIC; }

UserLaw::Results UserLaw::checked(int task, const Arguments& a) const {
  Results r = call(task, a);
  const std::string why = "loi de l'utilisateur" + (description_.name.empty() ? "" : " « " + description_.name + " »") + " : ";
  if (r.refused) throw Error(why + (r.message.empty() ? "appel refusé (tâche " + std::to_string(task) + ")" : r.message));
  if (r.status == GRAIN_UDSM_STOP)
    throw UserModelStop(why + (r.message.empty() ? "arrêt demandé par la bibliothèque" : r.message));
  if (r.status < 0) throw Error(why + (r.message.empty() ? "pas de solution pour cet incrément" : r.message));
  return r;
}

UserLaw::Results UserLaw::stressed(const Arguments& a) const {
  Results r = checked(GRAIN_UDSM_UPDATE, a);
  if (!plane(r.sigma).allFinite()) throw Error("loi de l'utilisateur : contrainte non finie");
  return r;
}

Tangent4 UserLaw::tangent(const Arguments& a, const Results& r) const {
  if (description_.tangent) {
    Arguments after = a;
    after.new_sigma = r.sigma, after.new_state = r.state;
    return plane(checked(GRAIN_UDSM_TANGENT, after).D);
  }
  const double h = std::max(kLeastPerturbation, kPerturbation * a.increment.d_eps.cwiseAbs().maxCoeff());
  Tangent4 out;
  for (int j = 0; j < 4; ++j) {
    Arguments moved = a;
    moved.increment.d_eps(j) += h;
    out.col(j) = (plane(stressed(moved).sigma) - plane(r.sigma)) / h;
  }
  return out;
}

UserState UserLaw::initialised(const UserPoint& at, const Stress4& sigma) const {
  UserState out;
  Arguments a(at);
  a.sigma = six(sigma);
  a.state.resize(static_cast<std::size_t>(state_count_));
  out.variables = checked(GRAIN_UDSM_INITIALISE, a).state;
  out.initialised = true;
  return out;
}

UserUpdate UserLaw::update(const UserPoint& at, const Stress4& sigma, const UserState& state, const UserIncrement& increment) const {
  Arguments a(at);
  a.sigma = six(sigma), a.state = state.variables;
  a.strain = state.strain, a.time = state.time, a.step = state.step;
  a.increment = increment;
  const Results r = stressed(a);
  UserUpdate out;
  out.sigma = plane(r.sigma);
  out.D = tangent(a, r);
  out.status = point_status(r.status);
  if (at.undrained && std::isfinite(r.p_excess)) out.p_excess = r.p_excess;
  out.state = {true, r.state, state.strain + increment.d_eps, state.time + increment.dt, state.step + 1};
  return out;
}

Tangent4 UserLaw::elastic(const UserPoint& at, const Stress4& sigma, const UserState& state) const {
  Arguments a(at);
  a.sigma = six(sigma), a.state = state.variables;
  a.strain = state.strain, a.time = state.time, a.step = state.step;
  const Tangent4 D = plane(checked(GRAIN_UDSM_ELASTIC, a).D);
  if (!D.allFinite() || !(D.diagonal().minCoeff() > 0)) throw Error("loi de l'utilisateur : matrice élastique non définie positive");
  return D;
}

std::optional<double> UserLaw::water_stiffness(const UserPoint& at, const Stress4& sigma, const UserState& state) const {
  Arguments a(at);
  a.sigma = six(sigma), a.state = state.variables;
  a.strain = state.strain, a.time = state.time, a.step = state.step;
  const double water = checked(water_task(), a).water;
  return std::isfinite(water) && water >= 0 ? std::optional(water) : std::nullopt;
}

void set_user_library_guard(std::function<bool(const std::string&)> allowed) {
  const std::lock_guard<std::mutex> alone(registry_lock);
  library_guard = std::move(allowed);
}

std::vector<UserModelDescription> user_models(const std::string& library, UserConvention convention) {
  return naming(library, [&] {
    const std::shared_ptr<Library> file = loaded(library);
    std::vector<UserModelDescription> out;
    for (int i = 1; i <= count_of(*file, convention).value_or(1); ++i) out.push_back(law_of(file, {library, convention, i, {}})->description());
    return out;
  });
}

namespace {

std::shared_ptr<const UserLaw> new_law(const UserModel& m) {
  return naming(m.library, [&] {
    const std::shared_ptr<Library> file = loaded(m.library);
    require(m.number >= 1 && m.number <= count_of(*file, m.convention).value_or(m.number), "pas de modèle " + std::to_string(m.number));
    const auto law = law_of(file, m);
    const std::size_t expected = law->description().parameters.size();
    require(expected == 0 || expected == m.parameters.size(),
            std::to_string(expected) + " paramètres attendus, " + std::to_string(m.parameters.size()) + " donnés");
    return law;
  });
}

}

std::shared_ptr<const UserLaw> user_law(const UserModel& m) {
  using Key = std::tuple<std::string, UserConvention, int, std::vector<double>>;
  static std::map<Key, std::shared_ptr<const UserLaw>> laws;
  static std::mutex lock;
  const std::lock_guard<std::mutex> alone(lock);
  const Key key{m.library, m.convention, m.number, m.parameters};
  if (const auto at = laws.find(key); at != laws.end()) return at->second;
  if (laws.size() >= kMaxLaws) laws.clear();
  return laws[key] = new_law(m);
}

}
