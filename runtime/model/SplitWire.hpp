#pragma once

// The layer split's wire (docs/server.md, "A model across Macs"),
// whose hello server/stage.py speaks too: a 64-byte little-endian header and a
// payload, shared by the head's Remote and a stage's server. A pass's payload is
// its rows of the residual stream as the layers read and write them, a decode
// step's layout, and which of its rows the draft reads.

#include "AwakeClock.hpp"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace splash::model::split {

inline constexpr uint32_t kMagic = 0x5049504B; // "KPIP"
// Bumped with every change of a message's meaning, as both Macs run one build.
// Version 8 carries the stream alone, sends back only the rows its head reads,
// and tells the stage where a prompt's images lie. Version 9 has both Macs run
// the layers' FFNs of a one-lane decode step (model/ShareLink.hpp). Version 10
// splits a NemoChonk (NemoSplit.hpp), whose Macs each work out the order of a
// prompt's rows: a change of NemoTurns, its costs too, is one of the protocol.
inline constexpr uint16_t kWireProto = 10;

// A pass's op is its kind; the rest are the head's control messages.
enum Op : uint16_t {
  kHello = 1,
  kStep = 2,
  kPrefill = 3,
  // Notes, which no answer follows (a failed one fails the next message that
  // has one).
  // A state the head caches at position `pos` of sequence `seq`, under the id
  // `a`, sent before the pass or the commit that reaches it.
  kSave = 15,
  // The head's acceptance of a decode step: the rows each of its lanes' paths
  // retained, a mask a lane, which the stage's commit writes.
  kCommit = 20,
  // A sequence's page list `b` (0 its base pages, then its window units') from
  // entry `pos` on, its end where the payload ends; `a` is 1 where the stage
  // checks that it holds what a pass reads (not a warmup's, whose pages nothing
  // wrote).
  kPages = 21,
  kCopied = 22,    // pages the head copied: pairs of ids, from and to
  kCleared = 23,   // pages the head zeroed
  kReleased = 24,  // `a` pages from id `pos`, whose memory the head released
  kDropState = 25, // the head let go of the state `a`
  kImages = 26,    // a sequence's images (ImageRows), which place its rows' RoPE
  // Messages the stage answers.
  // Puts the state `a` at `pos` into a sequence; failed where it is not held.
  kRestore = 16,
  // A sequence stands at `pos` again, as before the head's last command, which
  // the head runs once more; failed where its state cannot go back.
  kRewind = 27,
};
inline constexpr uint16_t kFail = 1;  // a header's flag: the stage could not do it
inline constexpr uint16_t kShared = 4; // a decode step whose FFNs the head runs its part of, in the exchanges stamped from `stamp` on
inline constexpr uint16_t kQuiet = 2; // a prompt chunk's flag: its answer is empty, and its captures come with the next one's that is not quiet

// magic, op, flags, id, seq, pos, rows, back, a, b, stamp, bytes, pad[4]
struct Header {
  uint32_t magic = kMagic;
  uint16_t op = 0, flags = 0;
  uint32_t id = 0;
  int32_t seq = -1, pos = 0, rows = 0;
  // The last rows of a pass whose stream its answer brings back.
  int32_t back = 0;
  int32_t a = 0, b = 0;
  uint32_t stamp = 0; // of a kShared step
  uint64_t bytes = 0;
  uint32_t pad[4] = {}; // a pass's capture layers and spans, counted
};
static_assert(sizeof(Header) == 64, "the split's header is 64 bytes");
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the split's wire is little-endian");

inline bool isNote(uint16_t op) { return op == kSave || (op >= kCommit && op <= kImages); }
inline bool isPass(uint16_t op) { return op == kStep || op == kPrefill; }
// Past any message's payload: a chunk's rows of the widest stream are 64 MiB.
inline constexpr uint64_t kMostPayloadBytes = uint64_t{1} << 28;
inline constexpr uint64_t kMostHelloBytes = 65536;

// A span of the draft's capture rows a pass exchanges: the stage's chunk rows
// [source, source + rows) of each capture layer's captured rows, which the
// head's captured hidden rows hold at [dest, dest + rows) of the layer's slot.
struct CaptureSpan {
  uint32_t source = 0;
  uint32_t dest = 0;
  uint32_t rows = 0;
};
static_assert(sizeof(CaptureSpan) == 12, "a capture span is three words");

// A decode step's lane on the wire: the stage's sequence of its request, the
// position of its first row, and its rows' place among the step's packed rows
// (SplashLaneRows). A pass's header `b` counts them.
struct StageLane {
  uint32_t seq = 0;
  uint32_t pos = 0;
  uint32_t first = 0;
  uint32_t rows = 0;
};
static_assert(sizeof(StageLane) == 16, "a stage lane is four words");

// Where an image lies in a sequence (ImageSpan), as its RoPE positions need it.
struct ImageRows {
  uint32_t offset = 0;
  uint32_t tokens = 0;
  uint32_t gridHeight = 0;
  uint32_t gridWidth = 0;
  uint32_t pool = 1;
  bool operator==(const ImageRows &) const = default;
};
static_assert(sizeof(ImageRows) == 20, "an image's rows are five words");

// A split's connection, on either end: small messages go at once, and a Mac
// that lost its power or its cable is found in about ten seconds, while a busy
// one still answers the kernel's probes. A message waits `seconds` at most.
inline void tune(int fd, int seconds) {
  const auto set = [fd](int level, int option, int value) { ::setsockopt(fd, level, option, &value, sizeof value); };
  set(IPPROTO_TCP, TCP_NODELAY, 1);
  set(SOL_SOCKET, SO_NOSIGPIPE, 1);
  set(SOL_SOCKET, SO_KEEPALIVE, 1);
  set(IPPROTO_TCP, TCP_KEEPALIVE, 4);
  set(IPPROTO_TCP, TCP_KEEPINTVL, 2);
  set(IPPROTO_TCP, TCP_KEEPCNT, 3);
  set(IPPROTO_TCP, TCP_RXT_CONNDROPTIME, 10);
  const timeval timeout{.tv_sec = seconds, .tv_usec = 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout);
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout);
}

// A hello or its answer: the values either end wrote after their keys in a JSON
// object (server/stage.py), none where there is none.
struct Hello final {
  std::string body;

  explicit Hello(std::string text) : body(std::move(text)) {}
  [[nodiscard]] std::optional<uint32_t> number(std::string_view key) const {
    std::string_view text = after(key);
    return take(text);
  }
  [[nodiscard]] std::string_view text(std::string_view key) const {
    const std::string_view value = after(key);
    return value.starts_with('"') ? value.substr(1, value.find('"', 1) - 1) : std::string_view{};
  }
  [[nodiscard]] bool query() const { return after("query").starts_with("true"); }
  [[nodiscard]] std::optional<std::pair<uint32_t, uint32_t>> layers() const {
    std::string_view text = after("layers");
    if (!skip(text, '[')) return std::nullopt;
    const std::optional<uint32_t> first = take(text);
    if (!first || !skip(text, ',')) return std::nullopt;
    const std::optional<uint32_t> end = take(text);
    return end ? std::optional(std::pair(*first, *end)) : std::nullopt;
  }

private:
  // `mark` and the spaces around it.
  [[nodiscard]] static bool skip(std::string_view &text, char mark) {
    const auto spaces = [&] { text.remove_prefix(std::min(text.find_first_not_of(" \t\r\n"), text.size())); };
    spaces();
    if (!text.starts_with(mark)) return false;
    text.remove_prefix(1);
    spaces();
    return true;
  }
  // What follows the key and its colon.
  [[nodiscard]] std::string_view after(std::string_view key) const {
    const std::string quoted = '"' + std::string(key) + '"';
    const size_t found = body.find(quoted);
    if (found == std::string::npos) return {};
    std::string_view rest = std::string_view(body).substr(found + quoted.size());
    return skip(rest, ':') ? rest : std::string_view{};
  }
  [[nodiscard]] static std::optional<uint32_t> take(std::string_view &text) {
    uint32_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc()) return std::nullopt;
    text.remove_prefix(size_t(end - text.data()));
    return value;
  }
};

// Where a stage takes the connection of its head's exchanges (ShareLink): a port
// of the address the head reached it at, for the one connection that opens with
// its key.
class ShareDoor final {
public:
  // At the address of `connection`'s own end; none where it cannot listen there.
  static std::optional<ShareDoor> open(int connection) {
    sockaddr_storage address{};
    socklen_t length = sizeof address;
    auto *at = reinterpret_cast<sockaddr *>(&address);
    if (::getsockname(connection, at, &length) != 0) return std::nullopt;
    in_port_t *port = at->sa_family == AF_INET    ? &reinterpret_cast<sockaddr_in *>(at)->sin_port
                      : at->sa_family == AF_INET6 ? &reinterpret_cast<sockaddr_in6 *>(at)->sin6_port
                                                  : nullptr;
    if (!port) return std::nullopt;
    *port = 0;
    ShareDoor door(::socket(at->sa_family, SOCK_STREAM, 0));
    if (door.fd_ < 0 || ::bind(door.fd_, at, length) != 0 || ::listen(door.fd_, 4) != 0 ||
        ::getsockname(door.fd_, at, &length) != 0)
      return std::nullopt;
    door.port_ = ntohs(*port);
    return door;
  }
  ShareDoor(ShareDoor &&other) noexcept
      : fd_(std::exchange(other.fd_, -1)), port_(other.port_), key_(other.key_) {}
  ShareDoor &operator=(ShareDoor &&) = delete;
  ~ShareDoor() {
    if (fd_ >= 0) ::close(fd_);
  }
  [[nodiscard]] uint32_t port() const noexcept { return port_; }
  [[nodiscard]] uint32_t key() const noexcept { return key_; }
  // The connection that brings the key within `seconds`, which gets it back, or
  // -1: the head shares over no connection that does not answer so.
  [[nodiscard]] int accept(int seconds) const;

private:
  explicit ShareDoor(int fd) : fd_(fd) {}
  int fd_ = -1;
  uint32_t port_ = 0, key_ = ::arc4random();
};

// Exactly n bytes, or false at the end.
inline bool readExact(int fd, void *data, size_t n) {
  auto *p = static_cast<uint8_t *>(data);
  while (n > 0) {
    const ssize_t r = ::read(fd, p, n);
    if (r <= 0) {
      if (r < 0 && errno == EINTR) continue;
      return false;
    }
    p += r;
    n -= size_t(r);
  }
  return true;
}

// Every part in order, in as few packets as they fill.
inline bool writeParts(int fd, std::span<iovec> parts) {
  while (!parts.empty()) {
    if (!parts.front().iov_len) {
      parts = parts.subspan(1);
      continue;
    }
    ssize_t w = ::writev(fd, parts.data(), int(std::min<size_t>(parts.size(), 16)));
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      return false;
    }
    while (w > 0) {
      iovec &part = parts.front();
      const size_t taken = std::min(size_t(w), part.iov_len);
      part.iov_base = static_cast<uint8_t *>(part.iov_base) + taken;
      part.iov_len -= taken;
      w -= ssize_t(taken);
      if (!part.iov_len) parts = parts.subspan(1);
    }
  }
  return true;
}
inline iovec part(const void *data, size_t bytes) { return {const_cast<void *>(data), bytes}; }
inline int ShareDoor::accept(int seconds) const {
  const auto deadline = AwakeClock::now() + std::chrono::seconds(seconds);
  for (;;) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - AwakeClock::now()).count();
    pollfd wait{fd_, POLLIN, 0};
    if (left <= 0 || ::poll(&wait, 1, int(left)) <= 0) return -1;
    const int fd = ::accept(fd_, nullptr, nullptr);
    if (fd < 0) return -1;
    // Its head brings the key at once; anyone else is let go, and told nothing.
    tune(fd, 1);
    uint32_t key = 0;
    iovec word[]{part(&key_, sizeof key_)};
    if (readExact(fd, &key, sizeof key) && key == key_ && writeParts(fd, word)) return fd;
    ::close(fd);
  }
}

// One header; false at the end, and for one that is not the wire's.
inline bool readHeader(int fd, Header *h) {
  return readExact(fd, h, sizeof *h) && h->magic == kMagic && h->bytes <= kMostPayloadBytes;
}

inline bool writeMessage(int fd, const Header &h, const void *payload, size_t bytes) {
  Header out = h;
  out.bytes = bytes;
  iovec parts[]{part(&out, sizeof out), part(payload, bytes)};
  return writeParts(fd, parts);
}

} // namespace splash::model::split
