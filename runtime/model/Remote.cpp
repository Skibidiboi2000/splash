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
#include <utility>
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

bool SocketRemote::pass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, int lanes,
                        const void *layout, size_t layout_bytes, void *x, void *y, void *inj, size_t xb, size_t yb,
                        size_t ib,
                        std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                        std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                        size_t captures_row_width) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!settle()) return false;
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
  const Captures own{{capture_slots.begin(), capture_slots.end()}, {capture_spans.begin(), capture_spans.end()},
                     static_cast<uint8_t *>(captures), capture_row, captures_row_width};
  size_t capture_bytes = own.bytes();
  if (kind == split::kPrefill)
    for (const Captures &quiet : kept_) capture_bytes += quiet.bytes();
  else if (!kept_.empty()) {
    lost_ = "the stage still keeps a prompt's captures";
    return false;
  }
  const size_t ids_bytes = capture_layers.size() * sizeof(uint32_t);
  const size_t spans_bytes = capture_spans.size() * sizeof(split::CaptureSpan);
  const size_t bytes = xb + yb + ib + layout_bytes + ids_bytes + spans_bytes;
  h.bytes = bytes;
  h.pad[0] = uint32_t(capture_layers.size());
  h.pad[1] = uint32_t(capture_spans.size());
  if (!sendPosted()) return false;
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
  for (const Captures &quiet : std::exchange(kept_, {}))
    if (!readCaptures(quiet)) return false;
  return readCaptures(own);
}

size_t SocketRemote::Captures::bytes() const {
  size_t count = 0;
  for (const split::CaptureSpan &span : spans) count += span.rows;
  return slots.size() * count * row;
}

bool SocketRemote::readCaptures(const Captures &captures) {
  for (const uint32_t slot : captures.slots)
    for (const split::CaptureSpan &span : captures.spans)
      for (uint32_t row = 0; row < span.rows; ++row)
        if (!split::readExact(fd_, captures.rows + uint64_t(span.dest + row) * captures.rowWidth +
                                      uint64_t(slot) * captures.row,
                              captures.row)) {
          lost_ = "the stage stopped answering (the connection ended)";
          return false;
        }
  return true;
}

bool SocketRemote::postChunk(int seq, int pos, int rows, const void *x, const void *y, const void *inj, size_t xb,
                             size_t yb, size_t ib, std::span<const uint32_t> capture_layers,
                             std::span<const uint32_t> capture_slots,
                             std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                             size_t captures_row_width) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!lost_.empty() || fd_ < 0) return false;
  // The head runs at most one chunk ahead of the stage: wait for the oldest
  // answer before sending a third chunk.
  while (owed_.size() >= 2)
    if (!readOwed()) return false;
  split::Header h;
  h.op = split::kPrefill;
  h.flags = split::kQuiet;
  h.id = next_id_++;
  h.seq = seq;
  h.pos = pos;
  h.rows = rows;
  const bool captured = !capture_layers.empty() && !capture_spans.empty();
  const size_t ids = captured ? capture_layers.size_bytes() : 0, spans = captured ? capture_spans.size_bytes() : 0;
  if (captured) {
    h.pad[0] = uint32_t(capture_layers.size());
    h.pad[1] = uint32_t(capture_spans.size());
  }
  h.bytes = xb + yb + ib + ids + spans;
  if (!sendPosted()) return false;
  if (!split::writeAll(fd_, &h, sizeof h) || (xb && !split::writeAll(fd_, x, xb)) ||
      (yb && !split::writeAll(fd_, y, yb)) || (ib && !split::writeAll(fd_, inj, ib)) ||
      (ids && !split::writeAll(fd_, capture_layers.data(), ids)) ||
      (spans && !split::writeAll(fd_, capture_spans.data(), spans))) {
    lost_ = "the stage stopped answering (the connection failed)";
    return false;
  }
  owed_.push_back(h.id);
  if (captured)
    kept_.push_back({{capture_slots.begin(), capture_slots.end()}, {capture_spans.begin(), capture_spans.end()},
                     static_cast<uint8_t *>(captures), capture_row, captures_row_width});
  return true;
}

bool SocketRemote::readOwed() {
  const uint32_t id = owed_.front();
  owed_.pop_front();
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) {
    lost_ = "the stage stopped answering (the connection ended)";
    return false;
  }
  if (answer.id != id) {
    lost_ = "the stage answered a message that was not sent";
    return false;
  }
  if (answer.flags & split::kFail) {
    std::string text;
    if (answer.bytes) {
      text.resize(size_t(answer.bytes));
      static_cast<void>(split::readExact(fd_, text.data(), text.size()));
    }
    lost_ = "the stage refused the pass: " + text;
    return false;
  }
  if (answer.bytes != 0) {
    lost_ = "the stage sent the wrong number of bytes back";
    return false;
  }
  return lost_.empty();
}

bool SocketRemote::settle() {
  while (!owed_.empty())
    if (!readOwed()) return false;
  return true;
}

int SocketRemote::control(split::Op op, int seq, int pos, int n_pend, int a, int b) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!settle()) return -1;
  split::Header h;
  h.op = op;
  h.seq = seq;
  h.pos = pos;
  h.n_pend = n_pend;
  h.a = a;
  h.b = b;
  h.id = next_id_++;
  if (!sendPosted()) return -1;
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
  default:
    return 0;
  }
}

void SocketRemote::post(split::Op op, uint32_t pos, uint32_t a, std::span<const std::byte> payload) {
  split::Header h;
  h.op = op;
  h.pos = int(pos);
  h.a = int(a);
  h.bytes = payload.size();
  const std::lock_guard<std::mutex> lock(postedMutex_);
  const auto *header = reinterpret_cast<const uint8_t *>(&h);
  const auto *bytes = reinterpret_cast<const uint8_t *>(payload.data());
  posted_.insert(posted_.end(), header, header + sizeof h);
  posted_.insert(posted_.end(), bytes, bytes + payload.size());
}

bool SocketRemote::sendPosted() {
  if (!lost_.empty() || fd_ < 0) return false;
  std::vector<uint8_t> notes;
  {
    const std::lock_guard<std::mutex> lock(postedMutex_);
    notes.swap(posted_);
    if (std::exchange(forgetTables_, false)) tables_.clear();
  }
  if (notes.empty() || split::writeAll(fd_, notes.data(), notes.size())) return true;
  lost_ = "the stage stopped answering (the connection failed)";
  return false;
}

bool SocketRemote::note(split::Op op, int seq, uint32_t pos, uint32_t a, uint32_t b,
                        std::span<const std::byte> payload) {
  if (!sendPosted()) return false;
  split::Header h;
  h.op = op;
  h.seq = seq;
  h.pos = int(pos);
  h.a = int(a);
  h.b = int(b);
  if (split::writeMessage(fd_, h, payload.data(), payload.size())) return true;
  lost_ = "the stage stopped answering (the connection failed)";
  return false;
}

void SocketRemote::copied(std::span<const kv::PageCopy> copies) {
  static_assert(sizeof(kv::PageCopy) == 2 * sizeof(uint32_t), "a page copy is two ids on the wire");
  post(split::kCopied, 0, 0, std::as_bytes(copies));
}

void SocketRemote::released(uint32_t first, uint32_t pages) {
  post(split::kReleased, first, pages, {});
  const std::lock_guard<std::mutex> lock(postedMutex_);
  forgetTables_ = true;
}

void SocketRemote::table(int seq, uint32_t unit, std::span<const uint32_t> pages, bool checked) {
  std::lock_guard<std::mutex> lock(mutex_);
  // First what the engine left: a page released since may be in the list again.
  if (seq < 0 || !sendPosted()) return;
  if (tables_.size() <= size_t(seq)) tables_.resize(size_t(seq) + 1);
  std::vector<Table> &lists = tables_[size_t(seq)];
  if (lists.size() <= unit) lists.resize(size_t{unit} + 1);
  Table &sent = lists[unit];
  const size_t shared = std::min(sent.pages.size(), pages.size());
  const auto same = size_t(std::mismatch(pages.begin(), pages.begin() + std::ptrdiff_t(shared), sent.pages.begin()).first -
                           pages.begin());
  if (same == pages.size() && same == sent.pages.size() && checked == sent.checked) return;
  if (!note(split::kPages, seq, uint32_t(same), checked, unit, std::as_bytes(pages.subspan(same)))) return;
  sent = {{pages.begin(), pages.end()}, checked};
}

void SocketRemote::save(int seq, uint32_t state, uint32_t tokens) {
  std::lock_guard<std::mutex> lock(mutex_);
  static_cast<void>(note(split::kSave, seq, tokens, state, 0, {}));
}

void SocketRemote::commit(std::span<const uint32_t> retainedRows) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!settle()) return;
  split::Header h;
  h.op = split::kCommit;
  h.seq = -1;
  h.rows = int(retainedRows.size());
  h.id = next_id_++;
  if (!sendPosted()) return;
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
  if (!settle()) return;
  split::Header h;
  h.op = split::kRope;
  h.seq = seq;
  h.a = rope_n;
  h.b = rope_delta;
  h.id = next_id_++;
  const size_t bytes = rope_n > 0 && table ? size_t(rope_n) * 3 * sizeof(int32_t) : 0;
  if (!sendPosted()) return;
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
