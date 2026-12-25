#pragma once

#include "model/Remote.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::model {

// The part of a NemoChonk one Mac of a split holds: the trunk blocks [first,
// end) with their recurrent states and K/V. The Mac of the first block, the
// split's head, also holds the embedding, the output head and the predictor,
// and samples; the Mac of the last one reads the trunk out and encodes images.
struct NemoPart final {
  static constexpr uint32_t blocks = 40;
  uint32_t first = 0, end = blocks;
  // Whether each block's routed experts lie on the Mac that does not hold the
  // block. They read what the block's mixer reads, so that both Macs' GPUs run a
  // block at once, each its part, and the rows cross between them (ShareLink).
  bool lends = false;
  // Whether the Macs of a split before `cut` can lend: each then has blocks with
  // routed experts enough that a prompt's rows take turns (NemoTurns).
  [[nodiscard]] static constexpr bool lendsAt(uint32_t cut) noexcept { return cut >= 4 && cut <= 33; }
  // Whether this Mac holds the routed experts of `block`.
  [[nodiscard]] constexpr bool routes(uint32_t block) const noexcept {
    return (block >= first && block < end) != lends;
  }
  [[nodiscard]] constexpr bool whole() const noexcept { return first == 0 && end == blocks; }
  [[nodiscard]] constexpr bool head() const noexcept { return first == 0; }
  [[nodiscard]] constexpr bool tail() const noexcept { return end == blocks; }
  // Whether it encodes images: beside the predictor the head has no room for the tower.
  [[nodiscard]] constexpr bool encodes() const noexcept { return tail(); }
};

namespace split {

// The messages of a NemoChonk's head, after the hello every split says
// (SplitWire.hpp). The notes and a plan have no answer; what they fail at fails
// the next message that has one.
enum NemoOp : uint16_t {
  // A command's lanes (NemoLane, `b` of them) and then the changed page ids of
  // each: its `rows` rows, of a prompt where `a` is 1, which fill chunks of
  // ExecutionLimits::prefillTokenBudget in order. Each chunk's residual streams follow in a
  // kNemoRows; the stage encodes its blocks before they come. `back` is 1 where
  // the head reads their readouts. Where the Macs lend their experts, the
  // exchanges a step's GPUs make for the head's blocks and then for the stage's
  // are stamped from `stamp` on, and the flag kShared asks the stage to say when its
  // GPU began (ShareLink::begun).
  kNemoPlan = 40,
  // A chunk's residual streams, answered with its last `back` readouts once the
  // stage ran it: none where they cross with the experts' rows (NemoPart::lends)
  // of a prompt.
  kNemoRows = 41,
  // Notes about lane `seq`: it starts over; it keeps the first `a` of the rows
  // its last command let it take back; its state is kept as `a`; it takes the
  // kept state `a` at `pos`; and the kept state `a` goes.
  kNemoReset = 42,
  kNemoCommit = 43,
  kNemoCapture = 44,
  kNemoRestore = 45,
  kNemoDrop = 46,
  // Notes about the K/V: the page `a` copied to `pos`, and the page `a` zeroed.
  kNemoCopied = 47,
  kNemoCleared = 48,
  // An image's pixels, its grid `rows` by `back` patches, answered with its embeddings.
  kNemoImage = 49,
};

// A lane's rows in one chunk of a plan, which start at `position`. The pages of its
// K/V from `firstPage` on follow the lanes, `pages` ids a lane, the ones before as
// the stage has them. The states after each of its rows stay until the commit where
// `keeps` is 1.
struct NemoLane final {
  uint32_t lane = 0, position = 0, rows = 0, keeps = 0, firstPage = 0, pages = 0;
};
static_assert(sizeof(NemoLane) == 24, "a planned lane is six words");

} // namespace split

// A split's head's side of the connection to its stage, which applies its
// messages in order. A command's plan goes out as the head submits it; its
// rows from a host step of that command, which brings the readouts back.
class NemoStageLink final : public std::enable_shared_from_this<NemoStageLink> {
public:
  explicit NemoStageLink(std::unique_ptr<SocketRemote> socket) : socket_(std::move(socket)) {}

  // The stage's part of a lane's captured state, which goes with this.
  class State final {
  public:
    State(std::shared_ptr<NemoStageLink> link, uint32_t id) : link_(std::move(link)), id_(id) {}
    ~State() { link_->note(split::kNemoDrop, 0, 0, id_); }
    State(const State &) = delete;
    State &operator=(const State &) = delete;
    [[nodiscard]] uint32_t id() const noexcept { return id_; }

  private:
    std::shared_ptr<NemoStageLink> link_;
    uint32_t id_;
  };

  void reset(uint32_t lane) { note(split::kNemoReset, lane, 0, 0); }
  void commit(uint32_t lane, uint32_t rows) { note(split::kNemoCommit, lane, 0, rows); }
  [[nodiscard]] std::shared_ptr<const State> capture(uint32_t lane);
  void restore(uint32_t lane, uint32_t state, uint32_t position) {
    note(split::kNemoRestore, lane, position, state);
  }
  void copied(uint32_t from, uint32_t to) { note(split::kNemoCopied, 0, to, from); }
  void cleared(uint32_t page) { note(split::kNemoCleared, 0, 0, page); }

  // What a command runs next: `pages` holds each lane's page ids up to its last row.
  struct Lane final {
    uint32_t lane = 0, position = 0, rows = 0;
    bool keeps = false;
    std::span<const uint32_t> pages;
  };
  void plan(std::span<const Lane> lanes, bool prompt, bool reads = true, uint32_t stamp = 0, bool tells = false);
  // Sends the streams of the next planned chunk, whose last `back` readouts a
  // later await(), one a chunk in order, puts in their places from `readouts`
  // on. Another thread may send while await() waits for a chunk to be sent.
  // False once the stage is lost.
  bool send(uint32_t rows, uint32_t back, std::span<const uint8_t> streams);
  bool await(uint32_t rows, uint32_t back, uint8_t *readouts, size_t rowBytes);
  // An image's embeddings, encoded by the stage.
  bool encode(uint32_t height, uint32_t width, std::span<const uint8_t> pixels, std::span<uint8_t> embeddings);

  [[nodiscard]] bool isLost() const noexcept { return socket_->isLost(); }
  // Whether it went away, not failed at a message.
  [[nodiscard]] bool ended() const { return socket_->ended(); }
  [[nodiscard]] std::string lost() const { return socket_->lost(); }
  void abandon(std::string why) { socket_->abandon(std::move(why)); }

private:
  void note(split::NemoOp op, uint32_t lane, uint32_t position, uint32_t a);
  std::unique_ptr<SocketRemote> socket_;
  uint32_t states_ = 0;
  std::mutex sending_;
  std::condition_variable wasSent_;
  std::deque<std::optional<uint32_t>> sent_; // the chunks whose answers were not awaited yet, none of a lost stage
  std::vector<std::vector<uint32_t>> pages_; // by lane, as the stage has them
};

} // namespace splash::model
