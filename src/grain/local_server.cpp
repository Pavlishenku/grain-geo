#include "grain/local_server.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "grain/core.h"
#include "grain/json.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace grain {

namespace {

constexpr int kTokenWords = 8;
constexpr int kLargestPort = 65535;
constexpr int kLookAgain = 100;
constexpr int kWaiting = 64;
constexpr std::size_t kPiece = 64 * 1024;
constexpr double kGoodbye = 1;
constexpr const char* kLeave = "HTTP/1.1 100 Continue\r\n\r\n";

#ifdef _WIN32
using Handle = SOCKET;
const Handle kNone = INVALID_SOCKET;
constexpr int kSendFlags = 0;
struct Network {
  Network() {
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0) throw Error("le réseau de la machine n'est pas disponible");
  }
  ~Network() { WSACleanup(); }
};
void open_network() { static const Network once; }
void close_handle(Handle s) { closesocket(s); }
int wait_for(pollfd& p, int ms) { return WSAPoll(&p, 1, ms); }
void leave_no_door(Handle s) {
  const BOOL on = TRUE;
  setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&on), sizeof on);
}
constexpr int kNoMoreToSend = SD_SEND;
void never_block(Handle s) {
  u_long on = 1;
  ioctlsocket(s, FIONBIO, &on);
}
bool would_block() { return WSAGetLastError() == WSAEWOULDBLOCK; }
#else
using Handle = int;
constexpr Handle kNone = -1;
constexpr int kSendFlags = MSG_NOSIGNAL;
void open_network() {}
void close_handle(Handle s) { ::close(s); }
int wait_for(pollfd& p, int ms) {
  const int n = ::poll(&p, 1, ms);
  return n < 0 && errno == EINTR ? 0 : n;
}
void leave_no_door(Handle s) {
  const int on = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
}
constexpr int kNoMoreToSend = SHUT_WR;
void never_block(Handle s) { ::fcntl(s, F_SETFL, ::fcntl(s, F_GETFL) | O_NONBLOCK); }
bool would_block() { return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR; }
#endif

class Socket {
 public:
  explicit Socket(Handle s = kNone) : s_(s) {}
  Socket(Socket&& o) noexcept : s_(o.s_) { o.s_ = kNone; }
  Socket& operator=(Socket&& o) noexcept {
    std::swap(s_, o.s_);
    return *this;
  }
  ~Socket() {
    if (s_ != kNone) close_handle(s_);
  }
  Handle get() const { return s_; }
  bool open() const { return s_ != kNone; }
  bool ready(bool to_read, int ms) const {
    pollfd p{};
    p.fd = s_;
    p.events = to_read ? POLLIN : POLLOUT;
    return wait_for(p, ms) > 0;
  }

 private:
  Handle s_;
};

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool same_secret(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  unsigned char gap = 0;
  for (std::size_t i = 0; i < a.size(); ++i) gap |= static_cast<unsigned char>(a[i] ^ b[i]);
  return gap == 0;
}
bool begins_with_scheme(const std::string& authorization, const std::string& scheme) {
  if (authorization.size() <= scheme.size() || authorization[scheme.size()] != ' ') return false;
  return std::equal(scheme.begin(), scheme.end(), authorization.begin(), [](char a, char b) { return a == (b >= 'A' && b <= 'Z' ? b - 'A' + 'a' : b); });
}

}

std::string new_access_token() {
  std::random_device system;
  std::uniform_int_distribution<std::uint32_t> word;
  std::string out;
  constexpr const char* digits = "0123456789abcdef";
  for (int i = 0; i < kTokenWords; ++i) {
    std::uint32_t w = word(system);
    for (int k = 0; k < 8; ++k, w >>= 4) out += digits[w & 15];
  }
  return out;
}

HttpResponse error_response(int status, const std::string& why) {
  json::Value v = json::Value::object();
  v.set("erreur", why);
  return {status, "application/json; charset=utf-8", v.dump(), {}};
}

std::optional<HttpResponse> access_refusal(const HttpRequest& request, const std::string& token, int port) {
  const std::string host = request.header("host"), here = ":" + std::to_string(port);
  if (host != "127.0.0.1" + here && host != "localhost" + here)
    return error_response(403, "l'en-tête Host ne désigne pas ce service");
  if (request.headers.contains("origin")) return error_response(403, "les requêtes d'une page web ne sont pas admises");
  const std::string authorization = request.header("authorization"), scheme = "bearer";
  if (begins_with_scheme(authorization, scheme)) {
    const std::size_t from = authorization.find_first_not_of(' ', scheme.size());
    if (from != std::string::npos && same_secret(authorization.substr(from), token)) return std::nullopt;
  }
  HttpResponse out = error_response(401, "jeton absent ou faux : en-tête « Authorization: Bearer <jeton> » attendu");
  out.headers.emplace_back("WWW-Authenticate", "Bearer");
  return out;
}

struct LocalServer::Impl {
  Impl(Answer a, LocalServerOptions o) : answer(std::move(a)), options(std::move(o)) {
    if (options.port < 0 || options.port > kLargestPort) throw Error("port du service : un nombre de 0 à 65535 est attendu");
    if (options.at_once < 1 || !(options.patience > 0)) throw Error("service local : nombre de connexions et délai strictement positifs attendus");
    if (options.token.empty()) options.token = new_access_token();
    listen_here();
    for (int i = 0; i < options.at_once; ++i) servers.emplace_back([this] { serve(); });
    door = std::thread([this] { take_connections(); });
  }
  ~Impl() { stop(); }

  void listen_here() {
    open_network();
    listener = Socket(::socket(AF_INET, SOCK_STREAM, 0));
    if (!listener.open()) throw Error("le service local ne peut pas ouvrir de connexion");
    leave_no_door(listener.get());
    sockaddr_in here{};
    here.sin_family = AF_INET;
    here.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    here.sin_port = htons(static_cast<std::uint16_t>(options.port));
    if (::bind(listener.get(), reinterpret_cast<const sockaddr*>(&here), sizeof here) != 0 || ::listen(listener.get(), kWaiting) != 0)
      throw Error("le port " + std::to_string(options.port) + " n'est pas libre : choisissez-en un autre, ou 0");
    socklen_t size = sizeof here;
    if (::getsockname(listener.get(), reinterpret_cast<sockaddr*>(&here), &size) != 0) throw Error("le port du service local n'est pas connu");
    port = ntohs(here.sin_port);
  }

  void stop() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      stopping = true;
    }
    wake.notify_all();
    if (door.joinable()) door.join();
    for (std::thread& t : servers)
      if (t.joinable()) t.join();
    listener = Socket();
    waiting.clear();
  }

  void take_connections() {
    while (!stopping) {
      if (!listener.ready(true, kLookAgain)) continue;
      Socket client(::accept(listener.get(), nullptr, nullptr));
      if (!client.open()) continue;
      never_block(client.get());
      {
        const std::lock_guard<std::mutex> lock(mutex);
        waiting.push_back(std::move(client));
      }
      wake.notify_one();
    }
  }

  void serve() {
    for (;;) {
      Socket client;
      {
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock, [this] { return stopping || !waiting.empty(); });
        if (stopping) return;
        client = std::move(waiting.front());
        waiting.pop_front();
      }
      try {
        converse(client);
      } catch (const std::exception&) {
      }
    }
  }

  bool send(const Socket& client, const std::string& text) const {
    auto last = Clock::now();
    for (std::size_t done = 0; done < text.size();) {
      if (!client.ready(false, kLookAgain)) {
        if (since(last) > options.patience || stopping) return false;
        continue;
      }
      const auto n = ::send(client.get(), text.data() + done, static_cast<int>(std::min(kPiece, text.size() - done)), kSendFlags);
      if (n < 0 && would_block()) continue;
      if (n <= 0) return false;
      done += static_cast<std::size_t>(n);
      last = Clock::now();
    }
    return true;
  }

  bool read(const Socket& client, HttpReader& reader) const {
    std::vector<char> piece(kPiece);
    auto last = Clock::now();
    for (;;) {
      if (!client.ready(true, kLookAgain)) {
        if (since(last) > options.patience || stopping) return false;
        continue;
      }
      const auto n = ::recv(client.get(), piece.data(), static_cast<int>(piece.size()), 0);
      if (n < 0 && would_block()) continue;
      if (n <= 0) return false;
      last = Clock::now();
      if (reader.take(piece.data(), static_cast<std::size_t>(n))) return true;
      if (!reader.wants_leave()) continue;
      if (access_refusal(reader.request(), options.token, port)) return true;
      if (!send(client, kLeave)) return false;
    }
  }

  void converse(const Socket& client) const {
    HttpReader reader(options.limits);
    if (!read(client, reader)) return;
    HttpResponse response;
    if (const auto status = reader.refusal()) {
      response = error_response(*status, "requête refusée : " + http_reason(*status));
    } else if (const auto refusal = access_refusal(reader.request(), options.token, port)) {
      response = *refusal;
    } else {
      try {
        response = answer(reader.request());
      } catch (const std::exception& e) {
        response = error_response(500, e.what());
      }
    }
    send(client, http_text(response, reader.request().method == "HEAD"));
    leave(client);
  }

  void leave(const Socket& client) const {
    ::shutdown(client.get(), kNoMoreToSend);
    std::vector<char> piece(kPiece);
    for (const auto begin = Clock::now(); since(begin) < kGoodbye && !stopping;) {
      if (!client.ready(true, kLookAgain)) continue;
      if (::recv(client.get(), piece.data(), static_cast<int>(piece.size()), 0) <= 0) return;
    }
  }

  Answer answer;
  LocalServerOptions options;
  int port = 0;
  Socket listener;
  std::atomic<bool> stopping{false};
  std::mutex mutex;
  std::condition_variable wake;
  std::deque<Socket> waiting;
  std::vector<std::thread> servers;
  std::thread door;
};

LocalServer::LocalServer(Answer answer, LocalServerOptions options) : impl_(std::make_unique<Impl>(std::move(answer), std::move(options))) {}
LocalServer::~LocalServer() = default;
int LocalServer::port() const { return impl_->port; }
const std::string& LocalServer::token() const { return impl_->options.token; }
std::string LocalServer::address() const { return "http://127.0.0.1:" + std::to_string(impl_->port); }
void LocalServer::stop() { impl_->stop(); }

}
