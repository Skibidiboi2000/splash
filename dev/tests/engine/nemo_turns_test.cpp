// The order two Macs that lend each other their experts run a prompt command in:
// each runs its own blocks over every chunk and the other's experts, all in turn;
// no wait of either's waits for itself, however long the pieces take; the head has
// taken a chunk's readouts before the next one's overwrite them; and both GPUs work
// nearly all along.

#include "model/NemoSplit.hpp"
#include "model/NemoTurns.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace {

using splash::model::NemoPart;
using Turns = splash::model::NemoTurns;
using Kind = Turns::Kind;

int failures = 0;

void expect(bool ok, const std::string &what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  ++failures;
}

std::vector<Turns::Block> blocks() {
  std::vector<Turns::Block> all;
  for (const char block : std::string("DDLARRLARRRLARRRLARRRLARRRLARRRLARRLARDD"))
    all.push_back(block == 'D'   ? Turns::Block::Dense
                  : block == 'L' ? Turns::Block::Alone
                  : block == 'A' ? Turns::Block::Attending
                                 : Turns::Block::Routed);
  return all;
}

bool asks(Kind kind) { return kind == Kind::Mixer || kind == Kind::Attention; }

void check(uint32_t cut, const std::vector<Turns::Chunk> &chunks, double most, const std::string &name) {
  const auto model = blocks();
  const Turns turns = Turns::of(model, cut, chunks);
  std::array<std::vector<Turns::Piece>, 2> own;
  std::array<std::vector<uint32_t>, 2> asked, lent;
  for (size_t m = 0; m < 2; ++m)
    for (const auto &piece : turns.order[m]) {
      if (piece.kind == Kind::Lent) lent[m].push_back(piece.chunk);
      else own[m].push_back(piece);
      if (asks(piece.kind)) asked[m].push_back(piece.chunk);
    }
  for (size_t m = 0; m < 2; ++m) {
    size_t at = 0;
    for (uint32_t c = 0; c < chunks.size(); ++c)
      for (size_t b = m ? cut : 0; b < (m ? model.size() : cut); ++b) {
        const bool splits = model[b] == Turns::Block::Routed || model[b] == Turns::Block::Attending;
        const bool ends = b + 1 == cut || b + 1 == model.size();
        if (splits) expect(at < own[m].size() && asks(own[m][at].kind) && own[m][at].chunk == c, name + ": a mixer"), ++at;
        expect(at < own[m].size() && own[m][at].chunk == c && own[m][at].ends == ends &&
                   (own[m][at].kind == Kind::Shared) == splits, name + ": a block's end"), ++at;
      }
    expect(at == own[m].size(), name + ": more pieces than blocks");
    expect(lent[m] == asked[1 - m], name + ": the lent experts of every block, in turn");
  }

  // Runs both orders piece by piece, a Mac's next one as soon as what it takes was sent.
  std::array<size_t, 2> at{}, mixed{}, made{}, joined{};
  std::vector<bool> streams(chunks.size()), readouts(chunks.size());
  for (bool moves = true; moves;) {
    moves = false;
    for (size_t m = 0; m < 2; ++m)
      while (at[m] < turns.order[m].size()) {
        const auto &piece = turns.order[m][at[m]];
        if (piece.kind == Kind::Lent) {
          if (mixed[1 - m] == made[m]) break;
          ++made[m];
        } else {
          // Its last block's rows are back before the next block begins.
          const bool begins = piece.kind != Kind::Shared;
          if (begins && joined[m] > made[1 - m]) break;
          const bool first = m && (at[m] == 0 || std::none_of(turns.order[m].begin(), turns.order[m].begin() + ptrdiff_t(at[m]), [&](const auto &p) {
            return p.kind != Kind::Lent && p.chunk == piece.chunk;
          }));
          if (first && !streams[piece.chunk]) break;
          if (asks(piece.kind)) ++mixed[m];
          if (piece.kind == Kind::Shared) ++joined[m];
          if (piece.ends && piece.kind == Kind::Shared && joined[m] > made[1 - m]) {
            --joined[m];
            break;
          }
          if (piece.ends) (m ? readouts : streams)[piece.chunk] = true;
        }
        ++at[m];
        moves = true;
      }
  }
  expect(at[0] == turns.order[0].size() && at[1] == turns.order[1].size(), name + ": both Macs get to the end");

  // The head makes its K/V of a chunk's readouts at its first routed block after the next chunk's first lent experts,
  // or with no blocks left at once: before the last of them, which the next readouts need.
  for (uint32_t c = 1; c < chunks.size(); ++c) {
    size_t runs = 0;
    const auto last = std::ranges::count(lent[0], c);
    bool due = false, taken = false;
    size_t left = own[0].size();
    for (const auto &piece : turns.order[0]) {
      if (piece.kind != Kind::Lent) --left;
      if (due && asks(piece.kind)) taken = true;
      if (piece.kind != Kind::Lent || piece.chunk != c) continue;
      if (due && !left) taken = true;
      ++runs;
      if (ptrdiff_t(runs) == last) expect(taken, name + ": a chunk's readouts are taken in time");
      due = true;
    }
  }

  const auto sent = turns.sent(1, true);
  expect(size_t(std::ranges::count_if(sent, [](const auto &rows) { return rows.rows == Turns::Rows::Readouts; })) == chunks.size() &&
             turns.sent(1, false).size() + chunks.size() == sent.size() &&
             turns.sent(0, true).size() == asked[0].size() + lent[0].size(),
         name + ": what each Mac sends");
  const double busy = double(turns.work[0] + turns.work[1]) / 2 / double(turns.duration);
  if (most > 0)
    std::printf("%-28s %6.2f s by its costs, both GPUs at work %.0f%%\n", name.c_str(), double(turns.duration) / 1e9, busy * 100);
  expect(busy >= most, name + ": both GPUs at work");
}

} // namespace

int main() {
  const auto chunks = [](uint32_t count, uint32_t last, uint64_t position) {
    std::vector<Turns::Chunk> all;
    for (uint32_t c = 0; c < count; ++c) {
      const uint32_t rows = c + 1 == count ? last : 2048;
      all.push_back({rows, uint64_t{rows} * position});
      position += rows;
    }
    return all;
  };
  for (const uint64_t position : {0ULL, 4'096ULL, 131'072ULL, 500'000ULL, 1'040'000ULL}) {
    const std::string at = " at " + std::to_string(position);
    for (const uint32_t last : {1U, 65U, 126U, 700U, 2048U})
      for (uint32_t count = last < 65 ? 2 : 1; count <= 4; ++count)
        for (uint32_t cut = 1; cut < NemoPart::blocks; ++cut)
          if (NemoPart::lendsAt(cut))
          check(cut, chunks(count, last, position), cut == 20 && last == 2048 ? count == 4 ? 0.82 : count == 1 ? 0.55 : 0.7 : 0.0,
                std::to_string(count) + " chunks, last " + std::to_string(last) + ", cut " + std::to_string(cut) + at);
  }
  // Lanes that share a chunk have keys of their own; a chunk may be short in the middle of none but the last place.
  check(20, {{2048, 2048ULL * 900'000}, {2048, 1000}, {300, 300ULL * 1'000'000}}, 0.5, "far, near, far");
  const auto begin = std::chrono::steady_clock::now();
  static_cast<void>(Turns::of(blocks(), 20, chunks(4, 2048, 0)));
  const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
  std::printf("an order takes %.2f ms\n", took);
  expect(took < 50, "an order is made in no time");
  std::printf("nemo-turns: %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
