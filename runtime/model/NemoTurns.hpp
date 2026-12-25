#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

// The order in which the two Macs of a split that lend each other their routed
// experts (NemoPart::lends) run a prompt command. The head runs its blocks over
// chunk after chunk, and the stage its own over the chunks the head is done
// with; a block with routed experts asks the other Mac for them as its mixer
// starts and needs them once its shared FFN ended. So each GPU has two chains to
// work on, its own blocks and the other's experts, and waits only where both wait
// for rows. Both Macs work the same order out, each for both: what one sends next
// is what the other takes next.
struct NemoTurns final {
  // What follows a block's mixer: a dense FFN, nothing, or a shared FFN and routed
  // experts, whose mixer is a recurrent one or, Attending, scores every key.
  enum class Block : uint8_t { Dense, Alone, Routed, Attending };
  // A block runs as one piece, but for those with routed experts: their mixer, or
  // their attention, and their shared FFN. Lent are the experts of the other Mac's
  // block.
  enum class Kind : uint8_t { Dense, Alone, Mixer, Attention, Shared, Lent };
  struct Piece final {
    Kind kind = Kind::Dense;
    uint32_t chunk = 0;
    // The last piece of its Mac's blocks over the chunk.
    bool ends = false;
  };
  struct Chunk final {
    uint32_t rows = 0;
    // The keys an attention scores for its rows, over all of them.
    uint64_t keys = 0;
  };
  // What a Mac sends beside the residual streams, over the rows of `chunk`: a
  // block's rows as its mixer starts, what the lent experts made of the other's,
  // and a chunk's readouts.
  enum class Rows : uint8_t { Asked, Made, Readouts };
  struct Sent final {
    Rows rows = Rows::Asked;
    uint32_t chunk = 0;
  };

  // The pieces of the head's GPU and of the stage's, in order.
  std::array<std::vector<Piece>, 2> order;
  // Nanoseconds the command takes by the costs the order was made with, and what
  // either GPU works in them.
  int64_t duration = 0;
  std::array<int64_t, 2> work{};

  // `blocks` are the model's, those before `cut` the head's.
  static NemoTurns of(std::span<const Block> blocks, uint32_t cut, std::span<const Chunk> chunks);
  // What Mac `mac` sends, in order; `reads` where the head takes the readouts.
  [[nodiscard]] std::vector<Sent> sent(size_t mac, bool reads) const;
};

} // namespace splash::model
