#pragma once
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace grain {

struct HttpRequest {
  std::string method;
  std::string path;
  std::map<std::string, std::string> query;
  std::map<std::string, std::string> headers;
  std::string body;
  std::string header(const std::string& name) const;
};

struct HttpResponse {
  int status = 200;
  std::string type;
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
};

struct HttpLimits {
  std::size_t header = 32 * 1024;
  std::size_t body = 256u * 1024 * 1024;
};

class HttpReader {
 public:
  explicit HttpReader(HttpLimits limits = {}) : limits_(limits) {}
  bool take(const char* data, std::size_t size);
  std::optional<int> refusal() const { return refusal_; }
  const HttpRequest& request() const { return request_; }
  bool wants_leave();

 private:
  bool refuse(int status);
  bool read_header(const std::string& text);
  HttpLimits limits_;
  HttpRequest request_;
  std::string pending_;
  std::optional<int> refusal_;
  std::size_t length_ = 0;
  bool in_body_ = false, leave_ = false;
};

std::string http_reason(int status);
std::string http_text(const HttpResponse& r, bool without_body = false);
std::optional<std::string> http_decoded(const std::string& text, bool plus = false);

}
