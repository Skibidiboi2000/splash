#include "model/Remote.hpp"

#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace splash::model {

// How long a stage may take to answer one message before the link is lost: a
// prefill pass of a full chunk over its layers takes seconds, not minutes.
constexpr int kAnswerTimeoutSeconds = 600;

SocketRemote::~SocketRemote() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (fd_ >= 0) {
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    fd_ = -1;
  }
}

std::string SocketRemote::connect(const std::string &host, const std::string &port) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *found = nullptr;
  if (const int err = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &found); err != 0)
    return std::string("cannot resolve ") + host + ": " + ::gai_strerror(err);
  std::string why = "no address for " + host;
  // The stage's engine binds its port as it starts, after the server that
  // took the assignment has spawned it: a refused connection is retried for a
  // minute before the link is called unreachable.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  for (;;) {
    for (addrinfo *ai = found; ai != nullptr && fd_ < 0; ai = ai->ai_next) {
      const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
      if (fd < 0) continue;
      if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
        // A stage that stops answering fails a read, never hangs the head: the
        // hop waits on the CPU between GPU commands, and a stuck wait there
        // stops the engine with no reason.
        timeval timeout{};
        timeout.tv_sec = kAnswerTimeoutSeconds;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
        std::lock_guard<std::mutex> lock(mutex_);
        fd_ = fd;
        why.clear();
        break;
      }
      why = std::string("cannot reach ") + host + ":" + port + " (" + std::strerror(errno) + ")";
      ::close(fd);
    }
    if (fd_ >= 0 || std::chrono::steady_clock::now() >= deadline) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  ::freeaddrinfo(found);
  return why;
}

std::string SocketRemote::hello(std::string_view digest, std::span<const std::pair<uint32_t, uint32_t>> assignment) {
  // The head's hello, which the stage server reads as it reads its own
  // (server/stage_server.py HeadSession): JSON with the wire's version, the
  // files' digest and the assignment.
  std::string body = "{\"proto\":" + std::to_string(split::kWireProto) + ",\"digest\":\"" +
                     std::string(digest) + "\",\"chain\":[],\"query\":false,\"assign\":[";
  for (size_t index = 0; index < assignment.size(); ++index)
    body += (index ? std::string(",") : std::string()) + "[" + std::to_string(assignment[index].first) + "," +
            std::to_string(assignment[index].second) + "]";
  body += "]}";
  std::lock_guard<std::mutex> lock(mutex_);
  if (!lost_.empty() || fd_ < 0) return "the stage is not connected";
  split::Header h;
  h.op = split::kHello;
  h.id = next_id_++;
  h.bytes = body.size();
  if (!split::writeMessage(fd_, h, body.data(), body.size())) {
    lost_ = "the stage stopped answering (the connection failed)";
    return lost_;
  }
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return lost_;
  }
  std::vector<char> payload(size_t(answer.bytes));
  if (answer.bytes && !split::readExact(fd_, payload.data(), payload.size())) {
    lost_ = "the stage stopped answering (the connection ended)";
    return lost_;
  }
  const std::string text(payload.begin(), payload.end());
  if (answer.flags & split::kFail) {
    lost_ = "the stage refused the split";
    return text.empty() ? lost_ : text;
  }
  return text;
}

std::string SocketRemote::lost() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return lost_;
}

bool SocketRemote::exchange(const split::Header &sent, const void *payload, void *back, size_t bytes) {
  // One message in flight: the ring answers in order (the mutex is held by
  // the caller).
  if (!lost_.empty() || fd_ < 0) return false;
  if (!split::writeMessage(fd_, sent, payload, sent.bytes)) {
    lost_ = "the stage stopped answering (the connection failed)";
    return false;
  }
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return false;
  }
  if (answer.id != sent.id) {
    lost_ = "the stage answered a message that was not sent";
    return false;
  }
  if (back != nullptr && answer.bytes > 0) {
    const size_t take = size_t(std::min<uint64_t>(answer.bytes, bytes));
    if (!split::readExact(fd_, back, take)) {
      lost_ = "the stage stopped answering (the connection ended)";
      return false;
    }
    // Anything past what the buffers hold is read and dropped.
    std::vector<uint8_t> rest(size_t(answer.bytes) - take);
    if (!rest.empty() && !split::readExact(fd_, rest.data(), rest.size())) {
      lost_ = "the stage stopped answering (the connection ended)";
      return false;
    }
  } else if (answer.bytes > 0) {
    std::vector<uint8_t> drop(size_t(answer.bytes));
    if (!split::readExact(fd_, drop.data(), drop.size())) {
      lost_ = "the stage stopped answering (the connection ended)";
      return false;
    }
  }
  return !(answer.flags & split::kFail);
}

bool SocketRemote::pass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, const void *layout,
                        size_t layout_bytes, void *x, void *y, void *inj, size_t xb, size_t yb, size_t ib,
                        std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                        void *captures, size_t capture_row, size_t captures_row_width,
                        uint32_t capture_offset) {
  std::lock_guard<std::mutex> lock(mutex_);
  split::Header h;
  h.op = kind;
  h.seq = seq;
  h.pos = pos;
  h.rows = rows;
  h.n_pend = n_pend;
  h.a = lane_cap;
  h.b = 0;
  h.id = next_id_++;
  // The rows as they are, in one payload: x, then y, then inj, a decode step's
  // layout (its tree rows and lane rows), then the captures of the layers the
  // stage runs (the layers' ids in the header's first words, the rows after).
  const size_t capture_bytes = captures ? capture_layers.size() * size_t(rows) * capture_row : 0;
  const size_t bytes = xb + yb + ib + layout_bytes + capture_bytes;
  h.bytes = bytes;
  h.pad[0] = capture_layers.size() > 0 ? capture_layers[0] : 0;
  h.pad[1] = capture_layers.size() > 1 ? capture_layers[1] : 0;
  if (!lost_.empty() || fd_ < 0) return false;
  if (!split::writeAll(fd_, &h, sizeof h)) {
    lost_ = "the stage stopped answering (the connection failed)";
    return false;
  }
  if ((xb && !split::writeAll(fd_, x, xb)) || (yb && !split::writeAll(fd_, y, yb)) ||
      (ib && !split::writeAll(fd_, inj, ib)) || (layout_bytes && !split::writeAll(fd_, layout, layout_bytes))) {
    lost_ = "the stage stopped answering (the connection failed)";
    return false;
  }
  {
    // Each capture layer's rows from its slot of the captured hidden rows, a
    // row of every capture's hidden values: slot s of row r at
    // r * captures_row_width + s * capture_row (capture_row is one hidden row's).
    const size_t rowWidth = captures_row_width;
    auto *source = static_cast<const uint8_t *>(captures);
    for (size_t at = 0; at < capture_layers.size(); ++at)
      for (int row = 0; row < rows; ++row)
        if (!split::writeAll(fd_, source + uint64_t(capture_offset + row) * rowWidth +
                                       uint64_t(capture_slots[at]) * capture_row,
                             capture_row)) {
          lost_ = "the stage stopped answering (the connection failed)";
          return false;
        }
  }
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return false;
  }
  if (answer.id != h.id || (answer.flags & split::kFail)) {
    lost_ = "the stage refused the pass";
    return false;
  }
  // A prefill comes back as its residual streams alone, its last block's
  // injection already applied; a step and a verify as all three (its layout
  // went out alone); then the captures.
  const size_t expect = (kind == split::kPrefill ? xb : xb + yb + ib) + capture_bytes;
  if (answer.bytes != expect) {
    lost_ = "the stage sent the wrong number of bytes back";
    return false;
  }
  if (xb && !split::readExact(fd_, x, xb)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return false;
  }
  if (kind != split::kPrefill) {
    if ((yb && !split::readExact(fd_, y, yb)) || (ib && !split::readExact(fd_, inj, ib))) {
      lost_ = "the stage stopped answering (the connection ended)";
      return false;
    }
  }
  {
    auto *destination = static_cast<uint8_t *>(captures);
    for (size_t at = 0; at < capture_layers.size(); ++at)
      for (int row = 0; row < rows; ++row)
        if (!split::readExact(fd_, destination + uint64_t(capture_offset + row) * captures_row_width +
                                      uint64_t(capture_slots[at]) * capture_row,
                              capture_row)) {
          lost_ = "the stage stopped answering (the connection ended)";
          return false;
        }
  }
  return true;
}

int SocketRemote::control(split::Op op, int seq, int pos, int n_pend, int a, int b) {
  std::lock_guard<std::mutex> lock(mutex_);
  split::Header h;
  h.op = op;
  h.seq = seq;
  h.pos = pos;
  h.n_pend = n_pend;
  h.a = a;
  h.b = b;
  h.id = next_id_++;
  if (!lost_.empty() || fd_ < 0) return -1;
  if (!split::writeMessage(fd_, h, nullptr, 0)) {
    lost_ = "the stage stopped answering (the connection failed)";
    return -1;
  }
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return -1;
  }
  if (answer.flags & split::kFail) {
    // The ring answers in order: a failed message's payload is read and
    // dropped, or the next message would read it as its header.
    std::vector<uint8_t> drop(size_t(answer.bytes));
    if (!drop.empty() && !split::readExact(fd_, drop.data(), drop.size())) lost_ = "the stage stopped answering (the connection ended)";
    return -1;
  }
  switch (op) {
  case split::kNewSeq:
    return answer.seq;
  case split::kGrow:
    return answer.b;
  case split::kNewCkpt:
    return answer.a;
  default:
    return 0;
  }
}

void SocketRemote::rope(int seq, int rope_n, int rope_delta, const int32_t *table) {
  std::lock_guard<std::mutex> lock(mutex_);
  split::Header h;
  h.op = split::kRope;
  h.seq = seq;
  h.a = rope_n;
  h.b = rope_delta;
  h.id = next_id_++;
  const size_t bytes = rope_n > 0 && table ? size_t(rope_n) * 3 * sizeof(int32_t) : 0;
  if (!lost_.empty() || fd_ < 0) return;
  if (!split::writeMessage(fd_, h, table, bytes)) {
    lost_ = "the stage stopped answering (the connection failed)";
    return;
  }
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return;
  }
}

} // namespace splash::model
