#include "model/Remote.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/VerifyTree.h"

#include <netdb.h>
#include <netinet/tcp.h>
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
  {
    std::lock_guard<std::mutex> lock(mutex_);
    asyncStop_ = true;
  }
  asyncCv_.notify_all();
  if (asyncThread_.joinable()) asyncThread_.join();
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
  const auto deadline = AwakeClock::now() + std::chrono::seconds(60);
  for (;;) {
    for (addrinfo *ai = found; ai != nullptr && fd_ < 0; ai = ai->ai_next) {
      const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
      if (fd < 0) continue;
      if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
        // The hop writes several small pieces per pass. Nagle plus a delayed
        // ACK would hold each piece for tens of milliseconds, which shows up
        // on every decode cycle; a split's link is dedicated and trusted.
        const int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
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
    if (fd_ >= 0 || AwakeClock::now() >= deadline) break;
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

bool SocketRemote::passLocked(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, int lanes,
                              const void *layout, size_t layout_bytes, void *x, void *y, void *inj, size_t xb,
                              size_t yb, size_t ib,
                              std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                              std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                              size_t captures_row_width) {
  std::lock_guard<std::mutex> lock(mutex_);
  split::Header h;
  h.op = kind;
  h.seq = seq;
  h.pos = pos;
  h.rows = rows;
  h.n_pend = n_pend;
  h.a = lane_cap;
  h.b = lanes;
  h.id = next_id_++;
  // The rows as they are, in one payload: x, then y, then inj, a decode step's
  // layout (its tree rows and lane rows), then the capture layers' trunk ids
  // and the spans of their rows the stage captures and sends back.
  uint32_t capture_rows = 0;
  for (const split::CaptureSpan &span : capture_spans) capture_rows += span.rows;
  const size_t capture_bytes = capture_layers.size() * size_t(capture_rows) * capture_row;
  const size_t ids_bytes = capture_layers.size() * sizeof(uint32_t);
  const size_t spans_bytes = capture_spans.size() * sizeof(split::CaptureSpan);
  const size_t bytes = xb + yb + ib + layout_bytes + ids_bytes + spans_bytes;
  h.bytes = bytes;
  h.pad[0] = uint32_t(capture_layers.size());
  h.pad[1] = uint32_t(capture_spans.size());
  if (!lost_.empty() || fd_ < 0) return false;
  // One write keeps the header and every small piece of a pass on the wire
  // together. TCP_NODELAY alone still leaves separate write syscalls, each of
  // which can be split by the kernel around the stage's read.
  std::vector<uint8_t> request(sizeof(split::Header) + bytes);
  std::memcpy(request.data(), &h, sizeof h);
  uint8_t *at = request.data() + sizeof(split::Header);
  const auto put = [&](const void *source, size_t count) {
    if (!count) return;
    std::memcpy(at, source, count);
    at += count;
  };
  put(x, xb);
  put(y, yb);
  put(inj, ib);
  put(layout, layout_bytes);
  put(capture_layers.data(), ids_bytes);
  put(capture_spans.data(), spans_bytes);
  if (!split::writeAll(fd_, request.data(), request.size())) {
    lost_ = "the stage stopped answering (the connection failed)";
    return false;
  }
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return false;
  }
  if (answer.id != h.id || (answer.flags & split::kFail)) {
    std::string text;
    if (answer.bytes) {
      text.resize(size_t(answer.bytes));
      static_cast<void>(split::readExact(fd_, text.data(), text.size()));
    }
    if (answer.id != h.id)
      lost_ = "the stage answered a message that was not sent";
    else
      lost_ = "the stage refused the pass: " + text;
    return false;
  }
  // A prefill comes back as its residual streams alone, its last block's
  // injection already applied; a step and a verify as all three (its layout
  // went out alone); then the captures of the layers the stage runs, layer by
  // layer in the order they went out, each span's rows.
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
      for (const split::CaptureSpan &span : capture_spans)
        for (uint32_t row = 0; row < span.rows; ++row)
          if (!split::readExact(fd_, destination + uint64_t(span.dest + row) * captures_row_width +
                                        uint64_t(capture_slots[at]) * capture_row,
                                capture_row)) {
            lost_ = "the stage stopped answering (the connection ended)";
            return false;
          }
  }
  return true;
}

void SocketRemote::asyncLoop() {
  for (;;) {
    std::shared_ptr<AsyncJob> job;
    int fd = -1;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      asyncCv_.wait(lock, [this] { return asyncStop_ || !asyncQueue_.empty(); });
      if (asyncStop_) return;
      job = asyncQueue_.front();
      asyncQueue_.pop_front();
      fd = fd_;
    }
    if (fd < 0 || !split::writeAll(fd, &job->request, sizeof job->request) ||
        (!job->requestPayload.empty() && !split::writeAll(fd, job->requestPayload.data(), job->requestPayload.size()))) {
      std::lock_guard<std::mutex> lock(mutex_);
      job->done = true;
      job->ok = false;
      job->why = "the stage stopped answering (the connection failed)";
      if (lost_.empty()) lost_ = job->why;
      asyncCv_.notify_all();
      return;
    }
    split::Header answer;
    if (!split::readHeader(fd, &answer)) {
      std::lock_guard<std::mutex> lock(mutex_);
      job->done = true;
      job->ok = false;
      job->why = "the stage stopped answering (the connection ended)";
      if (lost_.empty()) lost_ = job->why;
      asyncCv_.notify_all();
      return;
    }
    std::vector<uint8_t> payload(size_t(answer.bytes));
    if (answer.bytes && !split::readExact(fd, payload.data(), payload.size())) {
      std::lock_guard<std::mutex> lock(mutex_);
      job->done = true;
      job->ok = false;
      job->why = "the stage stopped answering (the connection ended)";
      if (lost_.empty()) lost_ = job->why;
      asyncCv_.notify_all();
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    job->reply = answer;
    job->response = std::move(payload);
    job->done = true;
    job->ok = !(answer.flags & split::kFail);
    if (!job->ok) job->why = "the stage refused the pass";
    asyncCv_.notify_all();
  }
}

uint32_t SocketRemote::postPass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, int lanes,
                                const void *layout, size_t layout_bytes, const void *x, const void *y,
                                const void *inj, size_t xb, size_t yb, size_t ib,
                                std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                                std::span<const split::CaptureSpan> capture_spans, size_t capture_row,
                                size_t captures_row_width) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!lost_.empty() || fd_ < 0) return 0;
  auto job = std::make_shared<AsyncJob>();
  job->id = next_id_++;
  job->request = split::Header{};
  job->request.magic = split::kMagic;
  job->request.op = kind;
  job->request.id = job->id;
  job->request.seq = seq;
  job->request.pos = pos;
  job->request.rows = rows;
  job->request.n_pend = n_pend;
  job->request.a = lane_cap;
  job->request.b = lanes;
  job->request.pad[0] = uint32_t(capture_layers.size());
  job->request.pad[1] = uint32_t(capture_spans.size());

  job->xb = xb;
  job->yb = yb;
  job->ib = ib;
  job->captureLayers.assign(capture_layers.begin(), capture_layers.end());
  job->captureSlots.assign(capture_slots.begin(), capture_slots.end());
  job->captureSpans.assign(capture_spans.begin(), capture_spans.end());
  job->captureRow = capture_row;
  job->capturesRowWidth = captures_row_width;
  const size_t idsBytes = capture_layers.size() * sizeof(uint32_t);
  const size_t spansBytes = capture_spans.size() * sizeof(split::CaptureSpan);
  job->request.bytes = xb + yb + ib + layout_bytes + idsBytes + spansBytes;
  job->requestPayload.resize(size_t(job->request.bytes));
  uint8_t *at = job->requestPayload.data();
  const auto put = [&](const void *source, size_t count) {
    if (!count) return;
    std::memcpy(at, source, count);
    at += count;
  };
  put(x, xb);
  put(y, yb);
  put(inj, ib);
  put(layout, layout_bytes);
  put(capture_layers.data(), idsBytes);
  put(capture_spans.data(), spansBytes);

  // Keep the reply layout in the job: waitPass uses these sizes, so no caller
  // buffer needs to stay alive between post and wait.
  job->why = std::string();
  asyncJobs_[job->id] = job;
  asyncQueue_.push_back(job);
  if (!asyncThread_.joinable()) asyncThread_ = std::thread([this] { asyncLoop(); });
  asyncCv_.notify_all();
  return job->id;
}

bool SocketRemote::waitPass(uint32_t id, void *x, void *y, void *inj, size_t, size_t, size_t,
                            void *captures, size_t, size_t, std::string *why) {
  std::shared_ptr<AsyncJob> job;
  {
    std::unique_lock<std::mutex> lock(mutex_);
    asyncCv_.wait(lock, [this, id] {
      auto found = asyncJobs_.find(id);
      return (found != asyncJobs_.end() && found->second->done) || !lost_.empty();
    });
    auto found = asyncJobs_.find(id);
    if (found == asyncJobs_.end()) {
      if (why) *why = lost_.empty() ? "no such split reply" : lost_;
      return false;
    }
    job = found->second;
  }
  if (!job->ok) {
    if (why) *why = job->why;
    return false;
  }
  const auto &answer = job->reply;
  const auto &payload = job->response;
  if (answer.id != id) {
    if (why) *why = "the stage answered a message that was not sent";
    return false;
  }
  size_t at = 0;
  const auto take = [&](void *destination, size_t count) {
    if (destination) std::memcpy(destination, payload.data() + at, count);
    at += count;
  };
  take(x, job->xb);
  if (answer.op != split::kPrefill) {
    take(y, job->yb);
    take(inj, job->ib);
  }
  for (size_t layer = 0; layer < job->captureLayers.size(); ++layer)
    for (const split::CaptureSpan &span : job->captureSpans)
      for (uint32_t row = 0; row < span.rows; ++row) {
        uint8_t *destination = static_cast<uint8_t *>(captures) + uint64_t(span.dest + row) * job->capturesRowWidth +
                               uint64_t(job->captureSlots[layer]) * job->captureRow;
        take(destination, job->captureRow);
      }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    asyncJobs_.erase(id);
  }
  return true;
}

bool SocketRemote::pass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, int lanes,
                        const void *layout, size_t layout_bytes, void *x, void *y, void *inj, size_t xb, size_t yb,
                        size_t ib,
                        std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                        std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                        size_t captures_row_width) {
  std::unique_lock<std::mutex> lock(mutex_);
  asyncCv_.wait(lock, [this] { return asyncQueue_.empty() && asyncJobs_.empty(); });
  lock.unlock();
  // Keep the original synchronous path exactly as it was; async jobs never
  // share the socket with it.
  return passLocked(kind, seq, pos, rows, n_pend, lane_cap, lanes, layout, layout_bytes, x, y, inj, xb, yb, ib,
                    capture_layers, capture_slots, capture_spans, captures, capture_row, captures_row_width);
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

void SocketRemote::commit(std::span<const uint32_t> retainedRows) {
  std::lock_guard<std::mutex> lock(mutex_);
  split::Header h;
  h.op = split::kCommit;
  h.seq = -1;
  h.rows = int(retainedRows.size());
  h.id = next_id_++;
  if (!lost_.empty() || fd_ < 0) return;
  if (!split::writeMessage(fd_, h, retainedRows.data(), retainedRows.size() * sizeof(uint32_t))) {
    lost_ = "the stage stopped answering (the connection failed)";
    return;
  }
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return;
  }
  if (answer.flags & split::kFail) {
    // The ring answers in order: a failed message's payload is read, so that
    // the next message does not read it as its header. A stage that failed
    // its commit holds KV and state the head's next step would build on, so
    // the head's passes fail from here on.
    std::vector<uint8_t> text(size_t(answer.bytes));
    if (!text.empty() && !split::readExact(fd_, text.data(), text.size()))
      lost_ = "the stage stopped answering (the connection ended)";
    else
      lost_ = "the stage failed the commit: " + std::string(text.begin(), text.end());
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
