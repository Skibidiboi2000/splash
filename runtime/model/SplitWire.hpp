#pragma once

// The layer split's wire (docs/server.md, "A model across Macs"),
// whose hello server/stage.py speaks too: a 64-byte little-endian header and a
// payload, shared by the head's Remote and a stage's server. A pass's payload is
// its rows of the residual stream as the layers read and write them, a decode
// step's layout, and which of its rows the draft reads.

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace splash::model::split {

inline constexpr uint32_t kMagic = 0x5049504B; // "KPIP"
// Bumped with every change of a message's meaning, as both Macs run one build.
// Version 8 carries the stream alone, sends back only the rows its head reads,
// and tells the stage where a prompt's images lie.
inline constexpr uint16_t kWireProto = 8;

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
inline constexpr uint16_t kQuiet = 2; // a prompt chunk's flag: its answer is empty, and its captures come with the next one's that is not quiet

// magic, op, flags, id, seq, pos, rows, back, a, b, reserved, bytes, pad[4]
struct Header {
  uint32_t magic = kMagic;
  uint16_t op = 0, flags = 0;
  uint32_t id = 0;
  int32_t seq = -1, pos = 0, rows = 0;
  // The last rows of a pass whose stream its answer brings back.
  int32_t back = 0;
  int32_t a = 0, b = 0;
  uint32_t reserved = 0;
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
