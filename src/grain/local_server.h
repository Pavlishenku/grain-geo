#pragma once
#include <functional>
#include <memory>
#include <string>

#include "grain/http_message.h"

namespace grain {

std::string new_access_token();

std::optional<HttpResponse> access_refusal(const HttpRequest& request, const std::string& token, int port);

HttpResponse error_response(int status, const std::string& why);

struct LocalServerOptions {
  int port = 0;
  std::string token;
  HttpLimits limits;
  int at_once = 8;
  double patience = 30;
};

class LocalServer {
 public:
  using Answer = std::function<HttpResponse(const HttpRequest&)>;

  LocalServer(Answer answer, LocalServerOptions options = {});
  ~LocalServer();
  LocalServer(const LocalServer&) = delete;
  LocalServer& operator=(const LocalServer&) = delete;

  int port() const;
  const std::string& token() const;
  std::string address() const;
  void stop();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
