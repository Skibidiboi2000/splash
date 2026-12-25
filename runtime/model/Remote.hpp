#pragma once

#include "model/SplitWire.hpp"
#include "ops/PagedKv.hpp"

#include <pthread.h>

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {

// Puts the calling thread on the fast cores. A split leaves both CPUs idle but
// for the moments between two GPUs' work, which macOS would run on the
// efficiency cores at their lowest clock: an M1 Pro's head then built a decode
// step in 8 ms, against 5.
inline void hurry() noexcept { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); }

// A pass's rows on their way to the stages: `rows` rows of `rowBytes` at
// `stream`, of a prompt chunk of sequence `seq` from `pos`, or of a decode step
// of `lanes` lanes with its `layout` (a SplashTreeRow a row, then a
// split::StageLane a lane). The stream after the stages' layers of the last
// `back` rows comes back in their place, and the draft's captures into theirs:
// of each capture layer (a trunk id, for the capture slot beside it) each
// span's rows, in the head's captured hidden rows of `rowWidth` bytes, `row`
// bytes a slot.
struct RemotePass final {
  split::Op kind = split::kPrefill;
  int seq = 0, pos = 0, rows = 0;
  int laneCap = 0, lanes = 0;
  std::span<const uint8_t> layout{};
  void *stream = nullptr;
  size_t rowBytes = 0;
  int back = 0;
  // The first stamp of the exchanges in which the head runs its part of the
  // stage's FFNs of a decode step, where it does (split::kShared).
  std::optional<uint32_t> shared{};
  struct Captures final {
    std::vector<uint32_t> layers, slots;
    std::vector<split::CaptureSpan> spans;
    uint8_t *rows = nullptr;
    size_t row = 0, rowWidth = 0;
    [[nodiscard]] bool empty() const noexcept { return layers.empty() || spans.empty(); }
    [[nodiscard]] size_t bytes() const noexcept;
  } captures{};
};

// The trunk layers other Macs hold, as a model split across Macs by layers sees
// them. Calls come in the order the model encodes its work, and the Macs apply
// them in that order. A pass waits for its rows on the CPU, never inside a GPU
// wait, so a slow network cannot trip the GPU's timeout.
class Remote : public kv::PageMirror {
public:
  ~Remote() override = default;

  // True once the stages' rows are back in the pass's buffers, false once they
  // are lost (the rows are then garbage; lost() says why).
  virtual bool pass(const RemotePass &pass) = 0;
  // Sends a prompt chunk none of whose rows the head reads back, and returns
  // once they are written: the stage runs it while the head runs its next
  // chunk. Its failure is found by a later message (lost()). Its captures are
  // in place once the prompt's next pass is back: they stay valid until then.
  virtual bool post(const RemotePass &pass) = 0;
  // A decode step's accepted paths: the rows each of its lanes retained (a
  // mask a lane, in the step's lane order, metal/abi/VerifyTree.h), which the
  // stages' commit writes while the head goes on. A failed one fails the next
  // pass.
  virtual void commit(std::span<const uint32_t> retainedRows) = 0;
  // The physical pages of a sequence's K/V, which the stages keep under the
  // same ids: before each of its passes, list 0 its blocks' base pages and
  // list `unit` the unit-th page of each block's window unit (kv::Layout::
  // windowUnitPages), kv::kAbsentPage where the window passed it. `checked`
  // has them verify that they hold what a pass reads.
  virtual void table(int seq, uint32_t unit, std::span<const uint32_t> pages, bool checked) = 0;
  // A sequence's images, before each of its passes: the stages rotate its rows
  // as the head does.
  virtual void images(int seq, std::span<const split::ImageRows> images) = 0;
  // The stages' part of a state the head caches (StageState): saved as the
  // sequence reaches `tokens`, in the pass or commit sent next or, where the
  // sequence stands there, at once. restore() is false where a stage does not
  // hold it, which leaves the sequence to start over.
  virtual uint32_t newState() = 0;
  virtual void save(int seq, uint32_t state, uint32_t tokens) = 0;
  virtual bool restore(int seq, uint32_t state, uint32_t tokens) = 0;
  virtual void dropState(uint32_t state) = 0;
  // Takes a sequence back to `tokens`, where the head's last command began, to
  // run that command again; false where the stages cannot.
  virtual bool rewind(int seq, uint32_t tokens) = 0;
  // Why the stages no longer answer, or "" while they do. isLost() waits for no
  // pass under way.
  virtual std::string lost() const = 0;
  virtual bool isLost() const noexcept = 0;
  // Whether they are lost as their connection ended, not for a message they
  // failed.
  virtual bool ended() const { return false; }
  // Loses the stages for a reason of the caller's, as if their connection had
  // ended, and ends a pass that waits for them: what they hold no longer follows
  // the head.
  virtual void abandon(std::string why) = 0;
  // The second connection to the stage, of a split whose Macs share their
  // layers' FFNs (ShareLink), which the caller owns from then on; -1 for none.
  virtual int takeShareConnection() { return -1; }
};

// The stages' part of one state the head caches, dropped with it.
class StageState final {
public:
  explicit StageState(std::shared_ptr<Remote> remote) : remote_(std::move(remote)), id_(remote_->newState()) {}
  ~StageState() { remote_->dropState(id_); }
  StageState(const StageState &) = delete;
  StageState &operator=(const StageState &) = delete;
  [[nodiscard]] uint32_t id() const noexcept { return id_; }

private:
  std::shared_ptr<Remote> remote_;
  uint32_t id_;
};

// The Remote of one connection to the stage.
class SocketRemote final : public Remote {
public:
  explicit SocketRemote(int fd) : fd_(fd) {}
  SocketRemote() = default;
  ~SocketRemote() override;

  // What a head asks of its stage: its own model's files, the layers
  // [first, end) after its own, the context YaRN stretches the rows' RoPE to
  // (RopeScaling::stretchedContextTokens), and at most the pages of a KV block
  // it names (kv::Layout::blockPages).
  struct Needs final {
    std::string_view model;
    std::pair<uint32_t, uint32_t> layers;
    uint32_t yarn = 0;
    uint32_t units = 1;
    // The channels a Mac runs of its own layers' FFNs where both share them
    // (QwenHybridLayout::sharedChannels), 0 where they do not: the stage
    // shares where its own are the same.
    uint32_t share = 0;
    // The lanes the head runs, of a family whose stage follows them (NemoStageLink), else 0.
    uint32_t lanes = 0;
    // The patches of the largest image the head takes, which that stage encodes.
    uint32_t imagePatches = 0;
  };
  // Connects to the stage at host:port with the head's hello, again while the
  // stage's engine starts. Returns why not, or "" once the stage serves it.
  std::string open(const std::string &host, const std::string &port, const Needs &needs);
  // The pages of KV the stage's memory holds, counted from id 0.
  [[nodiscard]] uint32_t pages() const noexcept { return pages_; }
  // Whether open() failed for what the stage said: it was reached.
  [[nodiscard]] bool refused() const noexcept { return refused_; }

  bool pass(const RemotePass &pass) override;
  bool post(const RemotePass &pass) override;
  void commit(std::span<const uint32_t> retainedRows) override;
  void table(int seq, uint32_t unit, std::span<const uint32_t> pages, bool checked) override;
  void images(int seq, std::span<const split::ImageRows> images) override;
  uint32_t newState() override { return nextState_++; }
  void save(int seq, uint32_t state, uint32_t tokens) override;
  bool restore(int seq, uint32_t state, uint32_t tokens) override {
    return control(split::kRestore, seq, tokens, state);
  }
  bool rewind(int seq, uint32_t tokens) override { return control(split::kRewind, seq, tokens, 0); }
  void dropState(uint32_t state) override { leave(split::kDropState, 0, state, {}); }
  void copied(std::span<const kv::PageCopy> copies) override;
  void cleared(std::span<const uint32_t> pages) override { leave(split::kCleared, 0, 0, std::as_bytes(pages)); }
  void released(uint32_t first, uint32_t pages) override;
  std::string lost() const override;
  bool isLost() const noexcept override { return isLost_.load(std::memory_order_acquire); }
  bool ended() const override;
  void abandon(std::string why) override;
  int takeShareConnection() override { return std::exchange(shareFd_, -1); }

  // The connection's own messages, for a family whose passes are other than
  // RemotePass's (NemoStageLink): a note that goes out before the next message,
  // a message of `parts` after the notes left, and the answer to message `id`,
  // which must hold exactly `bytes`. The last two are false once it is lost.
  void leave(split::Header h, std::span<const std::byte> payload);
  bool tell(split::Header h, std::span<const iovec> parts, uint32_t *id);
  bool hear(uint32_t id, void *data, size_t bytes);

private:
  // A note the engine thread leaves while a pass may be waiting for its
  // answer: it goes out before the next message, in the order left.
  void leave(split::Op op, uint32_t pos, uint32_t a, std::span<const std::byte> payload);
  // Sends a message without rows and reads its answer; false where the stage
  // could not do it, which does not lose it.
  bool control(split::Op op, int seq, uint32_t pos, uint32_t a);
  // The rest assume mutex_ is held.
  bool lose(std::string why, bool ended = false);
  // Writes the notes left, then one of its own.
  bool sendLeft();
  bool note(split::Op op, int seq, uint32_t pos, uint32_t a, uint32_t b, std::span<const std::byte> payload);
  // Sends a pass after the notes left.
  bool send(const RemotePass &pass, uint16_t flags, uint32_t *id);
  // Reads the answer to message `id` up to its payload, whose size it gives;
  // a failed one's payload is the reason, which loses the stage.
  bool answered(uint32_t id, const char *failure, uint64_t *bytes);
  // Reads the oldest quiet chunk's answer, or every one owed, in order.
  bool readOwed();
  bool settle();
  // Reads the captured rows of an answer, layer by layer, each span's rows.
  bool readCaptures(const RemotePass::Captures &captures);

  int fd_ = -1, shareFd_ = -1;
  uint32_t pages_ = 0;
  bool refused_ = false;
  mutable std::mutex mutex_;
  uint32_t nextId_ = 1;
  std::string lost_;
  bool ended_ = false;
  std::atomic<bool> isLost_{false};
  std::vector<RemotePass::Captures> kept_; // the quiet chunks' the stage keeps for the prompt's next pass, in order
  // A page list of a sequence as its stage holds it, and whether it is checked.
  struct Table final {
    std::vector<uint32_t> pages;
    bool checked = false;
  };
  std::vector<std::vector<Table>> tables_;             // by sequence, then list
  std::vector<std::vector<split::ImageRows>> images_; // by sequence
  std::atomic<uint32_t> nextState_{1};
  std::mutex leftMutex_;
  std::vector<uint8_t> left_;
  bool forgetTables_ = false; // pages went since the notes last did: the stage may hold no memory under a list's ids
  std::deque<uint32_t> owed_; // the quiet chunks whose answers are not read yet, oldest first
};

} // namespace splash::model
