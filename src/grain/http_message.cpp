#include "grain/http_message.h"

#include <algorithm>
#include <charconv>

namespace grain {

namespace {

constexpr const char* kEndOfHeader = "\r\n\r\n";
constexpr const char* kEndOfLine = "\r\n";

bool is_token(const std::string& s) {
  const auto allowed = [](unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || std::string("!#$%&'*+-.^_`|~").find(char(c)) != std::string::npos;
  };
  return !s.empty() && std::all_of(s.begin(), s.end(), allowed);
}
bool has_control(const std::string& s) {
  return std::any_of(s.begin(), s.end(), [](unsigned char c) { return (c < ' ' && c != '\t') || c == 0x7f; });
}
std::string lower(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  return s;
}
std::string trimmed(const std::string& s) {
  const auto first = s.find_first_not_of(" \t"), last = s.find_last_not_of(" \t");
  return first == std::string::npos ? std::string() : s.substr(first, last - first + 1);
}
int digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}
bool read_query(const std::string& text, std::map<std::string, std::string>& out) {
  for (std::size_t from = 0; from <= text.size();) {
    const std::size_t to = std::min(text.find('&', from), text.size());
    const std::string pair = text.substr(from, to - from);
    from = to + 1;
    if (pair.empty()) continue;
    const std::size_t equal = std::min(pair.find('='), pair.size());
    const auto name = http_decoded(pair.substr(0, equal), true);
    const auto value = http_decoded(equal < pair.size() ? pair.substr(equal + 1) : std::string(), true);
    if (!name || !value) return false;
    out[*name] = *value;
  }
  return true;
}

}

std::string HttpRequest::header(const std::string& name) const {
  const auto at = headers.find(name);
  return at == headers.end() ? std::string() : at->second;
}

bool HttpReader::refuse(int status) {
  refusal_ = status;
  return true;
}

bool HttpReader::wants_leave() {
  const bool out = leave_;
  leave_ = false;
  return out;
}

bool HttpReader::read_header(const std::string& text) {
  std::size_t end = text.find(kEndOfLine);
  const std::string line = text.substr(0, end);
  const std::size_t first = line.find(' '), second = line.rfind(' ');
  if (first == std::string::npos || second == first) return refuse(400);
  request_.method = line.substr(0, first);
  const std::string target = line.substr(first + 1, second - first - 1), version = line.substr(second + 1);
  if (!is_token(request_.method) || has_control(target) || target.find(' ') != std::string::npos || target.empty() || target[0] != '/')
    return refuse(400);
  if (version != "HTTP/1.1" && version != "HTTP/1.0") return refuse(version.starts_with("HTTP/") ? 505 : 400);
  const std::size_t question = std::min(target.find('?'), target.size());
  const auto path = http_decoded(target.substr(0, question));
  if (!path || !read_query(question < target.size() ? target.substr(question + 1) : std::string(), request_.query)) return refuse(400);
  request_.path = *path;
  while (end < text.size()) {
    const std::size_t from = end + 2;
    end = std::min(text.find(kEndOfLine, from), text.size());
    const std::string field = text.substr(from, end - from);
    const std::size_t colon = field.find(':');
    if (colon == std::string::npos || !is_token(field.substr(0, colon)) || has_control(field)) return refuse(400);
    const auto [at, fresh] = request_.headers.emplace(lower(field.substr(0, colon)), trimmed(field.substr(colon + 1)));
    if (!fresh) {
      if (at->first == "host" || at->first == "authorization") return refuse(400);
      at->second += ", " + trimmed(field.substr(colon + 1));
    }
  }
  if (version == "HTTP/1.1" && !request_.headers.contains("host")) return refuse(400);
  if (request_.headers.contains("transfer-encoding")) return refuse(411);
  if (const auto at = request_.headers.find("content-length"); at != request_.headers.end()) {
    const std::string& n = at->second;
    const auto [stop, failure] = std::from_chars(n.data(), n.data() + n.size(), length_);
    if (failure == std::errc::result_out_of_range) return refuse(413);
    if (n.empty() || failure != std::errc() || stop != n.data() + n.size()) return refuse(400);
    if (length_ > limits_.body) return refuse(413);
  } else if (request_.method == "POST" || request_.method == "PUT" || request_.method == "PATCH") {
    return refuse(411);
  }
  leave_ = length_ > 0 && lower(request_.header("expect")) == "100-continue";
  in_body_ = true;
  return false;
}

bool HttpReader::take(const char* data, std::size_t size) {
  if (refusal_) return true;
  if (!in_body_) {
    const std::size_t searched = pending_.size() < 3 ? 0 : pending_.size() - 3;
    pending_.append(data, size);
    const std::size_t end = pending_.find(kEndOfHeader, searched);
    if (std::min(end, pending_.size()) > limits_.header) return refuse(431);
    if (end == std::string::npos) return false;
    if (read_header(pending_.substr(0, end))) return true;
    request_.body = pending_.substr(end + 4);
    pending_.clear();
  } else {
    request_.body.append(data, size);
  }
  if (request_.body.size() < length_) return false;
  request_.body.resize(length_);
  leave_ = false;
  return true;
}

std::string http_reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 201: return "Created";
    case 202: return "Accepted";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 415: return "Unsupported Media Type";
    case 422: return "Unprocessable Content";
    case 431: return "Request Header Fields Too Large";
    case 503: return "Service Unavailable";
    case 505: return "HTTP Version Not Supported";
    default: return "Internal Server Error";
  }
}

std::string http_text(const HttpResponse& r, bool without_body) {
  std::string out = "HTTP/1.1 " + std::to_string(r.status) + " " + http_reason(r.status) + kEndOfLine;
  if (!r.type.empty()) out += "Content-Type: " + r.type + kEndOfLine;
  if (r.status != 204) out += "Content-Length: " + std::to_string(r.body.size()) + kEndOfLine;
  for (const auto& [name, value] : r.headers) out += name + ": " + value + kEndOfLine;
  out += std::string("Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close") + kEndOfHeader;
  if (!without_body && r.status != 204) out += r.body;
  return out;
}

std::optional<std::string> http_decoded(const std::string& text, bool plus) {
  std::string out;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '+' && plus) {
      out += ' ';
    } else if (text[i] != '%') {
      out += text[i];
    } else {
      const int high = i + 1 < text.size() ? digit(text[i + 1]) : -1, low = i + 2 < text.size() ? digit(text[i + 2]) : -1;
      if (high < 0 || low < 0) return std::nullopt;
      out += char(high * 16 + low);
      i += 2;
    }
  }
  return out;
}

}
