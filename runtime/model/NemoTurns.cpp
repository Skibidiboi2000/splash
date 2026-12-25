#include "model/NemoTurns.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::model {
namespace {

using Block = NemoTurns::Block;
using Chunk = NemoTurns::Chunk;
using Kind = NemoTurns::Kind;
using Piece = NemoTurns::Piece;

// Nanoseconds a row takes in each kind of piece on two M1 Pros, in chunks of
// 2,048 rows: only their ratios shape the order.
constexpr std::array<int64_t, 6> kRow{83'000, 40'000, 32'000, 37'000, 22'000, 57'000};
// A thousand keys scored for a row.
constexpr int64_t kThousandKeys = 540;
// A row's way to the other Mac for its experts, and its residual streams'.
constexpr int64_t kPass = 4'500, kStreams = 17'000;
// What a GPU waits, a row, for the piece that should go first though another could start.
constexpr int64_t kPatience = 7'500;

constexpr int64_t kNever = std::numeric_limits<int64_t>::max();

struct Mac final {
  std::vector<Piece> own;
  size_t next = 0;
  // When the GPU is free, and when the next own piece has what it reads.
  int64_t free = 0, ready = 0;
  // When the rows the last mixer asked about are at the other Mac, until that ran
  // them; when they are back; and when the shared FFN beside them ended.
  int64_t asked = kNever, back = kNever, shared = kNever;
};

constexpr bool asks(Kind kind) noexcept { return kind == Kind::Mixer || kind == Kind::Attention; }

// The order where a Mac runs its own pieces of the kinds in `eager`, a bit each,
// before the experts it lends, and those before its other pieces.
NemoTurns ordered(std::array<Mac, 2> macs, std::span<const Chunk> chunks, uint32_t eager) {
  const auto cost = [&](Kind kind, uint32_t chunk) {
    return int64_t{chunks[chunk].rows} * kRow[size_t(kind)] +
           (kind == Kind::Attention ? int64_t(chunks[chunk].keys / 1000) * kThousandKeys : 0);
  };
  NemoTurns turns;
  // When each chunk's residual streams are at the stage.
  std::vector<int64_t> streams(chunks.size(), kNever);
  // The next own piece ended at `end`, with all its block takes from the other Mac.
  const auto finish = [&](size_t m, int64_t end) {
    const Piece &piece = macs[m].own[macs[m].next++];
    macs[m].ready = end;
    if (!m && piece.ends) streams[piece.chunk] = end + int64_t{chunks[piece.chunk].rows} * kStreams;
  };
  const auto join = [&](size_t m) {
    Mac &mac = macs[m];
    if (mac.shared == kNever || mac.back == kNever) return;
    const int64_t end = std::max(std::exchange(mac.shared, kNever), std::exchange(mac.back, kNever));
    // The end of a chunk's blocks waits for its rows before anything else runs.
    if (mac.own[mac.next].ends) mac.free = std::max(mac.free, end);
    finish(m, end);
  };
  const auto ownStart = [&](size_t m) {
    const Mac &mac = macs[m];
    if (mac.next == mac.own.size() || mac.ready == kNever) return kNever;
    const bool begins = m && (!mac.next || mac.own[mac.next - 1].ends);
    const int64_t came = begins ? streams[mac.own[mac.next].chunk] : 0;
    return came == kNever ? kNever : std::max({mac.free, mac.ready, came});
  };
  const auto lentStart = [&](size_t m) {
    const Mac &mac = macs[m];
    const bool ending = mac.shared != kNever && mac.own[mac.next].ends;
    return macs[1 - m].asked == kNever || ending ? kNever : std::max(mac.free, macs[1 - m].asked);
  };
  for (;;) {
    const std::array<int64_t, 2> own{ownStart(0), ownStart(1)}, lent{lentStart(0), lentStart(1)};
    const size_t m = std::min(own[1], lent[1]) < std::min(own[0], lent[0]);
    const int64_t first = std::min(own[m], lent[m]);
    if (first == kNever) break;
    Mac &mac = macs[m], &other = macs[1 - m];
    const int64_t latest = first + int64_t{chunks.front().rows} * kPatience;
    const bool goesFirst = own[m] <= latest && (eager >> uint32_t(mac.own[mac.next].kind) & 1U);
    const bool lends = lent[m] <= latest && !goesFirst;
    const Piece piece = lends ? Piece{Kind::Lent, other.own[other.next].chunk} : mac.own[mac.next];
    const int64_t start = lends ? lent[m] : own[m], end = start + cost(piece.kind, piece.chunk);
    turns.order[m].push_back(piece);
    turns.work[m] += end - start;
    mac.free = end;
    const int64_t pass = int64_t{chunks[piece.chunk].rows} * kPass;
    if (lends) {
      other.asked = kNever;
      other.back = end + pass;
      join(1 - m);
    } else if (asks(piece.kind)) {
      mac.asked = start + pass;
      mac.ready = end;
      ++mac.next;
    } else if (piece.kind == Kind::Shared) {
      mac.shared = end;
      mac.ready = kNever;
      join(m);
    } else {
      finish(m, end);
    }
  }
  if (macs[0].next != macs[0].own.size() || macs[1].next != macs[1].own.size())
    throw std::logic_error("a split's command waits for itself");
  turns.duration = std::max(macs[0].free, macs[1].free);
  return turns;
}

} // namespace

NemoTurns NemoTurns::of(std::span<const Block> blocks, uint32_t cut, std::span<const Chunk> chunks) {
  if (!cut || cut >= blocks.size() || chunks.empty()) throw std::invalid_argument("a split's command has no such order");
  std::array<Mac, 2> macs;
  for (uint32_t c = 0; c < chunks.size(); ++c)
    for (size_t b = 0; b < blocks.size(); ++b) {
      std::vector<Piece> &own = macs[b >= cut].own;
      if (blocks[b] == Block::Routed) own.push_back({Kind::Mixer, c});
      if (blocks[b] == Block::Attending) own.push_back({Kind::Attention, c});
      own.push_back({blocks[b] == Block::Dense   ? Kind::Dense
                     : blocks[b] == Block::Alone ? Kind::Alone
                                                 : Kind::Shared,
                     c, b + 1 == cut || b + 1 == blocks.size()});
    }
  // No one rule fits every length of the attentions: the shortest order of all.
  NemoTurns best;
  for (uint32_t eager = 0; eager < 1U << uint32_t(Kind::Lent); ++eager)
    if (NemoTurns turns = ordered(macs, chunks, eager); best.order[0].empty() || turns.duration < best.duration)
      best = std::move(turns);
  return best;
}

std::vector<NemoTurns::Sent> NemoTurns::sent(size_t mac, bool reads) const {
  std::vector<Sent> sent;
  for (const Piece &piece : order.at(mac)) {
    if (asks(piece.kind)) sent.push_back({Rows::Asked, piece.chunk});
    if (piece.kind == Kind::Lent) sent.push_back({Rows::Made, piece.chunk});
    if (mac == 1 && piece.ends && reads) sent.push_back({Rows::Readouts, piece.chunk});
  }
  return sent;
}

} // namespace splash::model
