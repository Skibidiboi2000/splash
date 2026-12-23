#pragma once

// The layer split's wire (docs/superpowers/plans/2026-12-20-two-mac-layer-split),
// the native side of server/stage_wire.py: a 64-byte little-endian header and a
// payload, shared by the head's Remote and a stage's server. A pass's payload is
// its rows of the residual streams (x), the block output (y) and the injection
// weights (inj), as the layers read and write them.

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>

namespace splash::model::split {

inline constexpr uint32_t kMagic = 0x5049504B; // "KPIP"
// Version 7 names a page list of a sequence, whose blocks hold window pages
// beside their base page. Version 6 gives the stage the head's page ids and has it save and restore a
// state beside each of the head's, so that a prompt resumes on both Macs.
// Version 5 lets a quiet chunk carry captures, which its stage keeps for the
// next prompt chunk's answer. Version 4 adds quiet prompt chunks. Version 3 sends a decode step's lanes
// (each its sequence, position and rows) and the accepted paths of all of
// them in one commit; version 2 sent one lane's layout and a commit a lane.
// Version 2 sent capture layer ids and row spans separately; version 1
// carried at most two capture ids in header words and one row run per layer.
inline constexpr uint16_t kWireProto = 7;

// A pass's op is its kind; the rest are the head's control messages.
enum Op : uint16_t {
  kHello = 1,
  kStep = 2,
  kPrefill = 3,
  kVerify = 4,
  kNewSeq = 10,
  kGrow = 11,
  kDropKv = 12,
  kReset = 13,
  // A state the head caches at position `pos` of sequence `seq`, under the id
  // `a`: a note, sent before the pass or the commit that reaches it. Restoring
  // it into a sequence is answered, a failure where the stage does not hold it.
  kSave = 15,
  kRestore = 16,
  kFlush = 17,
  kRope = 18,
  kPing = 19,
  // The head's acceptance of a decode step: the rows each of its lanes'
  // paths retained (a mask a lane, `rows` of them in the payload), which the
  // stage's commit writes.
  kCommit = 20,
  // Notes, which no answer follows (a failed one fails the next message that
  // has one). A sequence's page list `b` (0 its base pages, then its window
  // units') from entry `pos` on, its end where the payload ends; `a` is 1 where the stage checks that it holds what a pass
  // reads (not a warmup's, whose pages nothing wrote).
  kPages = 21,
  kCopied = 22,   // pages the head copied: pairs of ids, from and to
  kCleared = 23,  // pages the head zeroed
  kReleased = 24, // `a` pages from id `pos`, whose memory the head released
  kDropState = 25, // the head let go of the state `a`
};
inline constexpr uint16_t kFail = 1;  // a header's flag: the stage could not do it
inline constexpr uint16_t kQuiet = 2; // a prompt chunk's flag: its answer is empty, and its captures come with the next one's that is not quiet

// magic, op, flags, id, seq, pos, rows, n_pend, a, b, reserved, bytes, pad[4]
struct Header {
  uint32_t magic = kMagic;
  uint16_t op = 0, flags = 0;
  uint32_t id = 0;
  int32_t seq = -1, pos = 0, rows = 0, n_pend = 0, a = 0, b = 0;
  uint32_t reserved = 0;
  uint64_t bytes = 0;
  uint32_t pad[4] = {};
};
static_assert(sizeof(Header) == 64, "the split's header is 64 bytes");
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the split's wire is little-endian");

inline bool isNote(uint16_t op) { return op == kSave || (op >= kPages && op <= kDropState); }
inline bool isPass(uint16_t op) { return op == kStep || op == kPrefill || op == kVerify; }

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

// Exactly n bytes, or fewer at the end.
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

inline bool writeAll(int fd, const void *data, size_t n) {
  const auto *p = static_cast<const uint8_t *>(data);
  while (n > 0) {
    const ssize_t w = ::write(fd, p, n);
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      return false;
    }
    p += w;
    n -= size_t(w);
  }
  return true;
}

// One header; false at the end (errno set for a broken one).
inline bool readHeader(int fd, Header *h) {
  if (!readExact(fd, h, sizeof *h)) return false;
  return h->magic == kMagic;
}

// A header and its payload (up to `limit` bytes; nullptr reads and drops it).
inline bool readMessage(int fd, Header *h, void *payload, size_t limit = 1u << 30) {
  if (!readHeader(fd, h)) return false;
  if (h->bytes > limit) return false;
  if (payload == nullptr) {
    uint8_t scratch[65536];
    uint64_t left = h->bytes;
    while (left > 0) {
      const size_t n = size_t(std::min<uint64_t>(left, sizeof scratch));
      if (!readExact(fd, scratch, n)) return false;
      left -= n;
    }
    return true;
  }
  return readExact(fd, payload, size_t(h->bytes));
}

inline bool writeMessage(int fd, const Header &h, const void *payload, size_t bytes) {
  Header out = h;
  out.magic = kMagic;
  out.bytes = bytes;
  if (!writeAll(fd, &out, sizeof out)) return false;
  return bytes == 0 || writeAll(fd, payload, bytes);
}

} // namespace splash::model::split
