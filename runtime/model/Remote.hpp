#pragma once

#include "model/SplitWire.hpp"
#include "ops/PagedKv.hpp"

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {

// The trunk layers other Macs hold, as a model split across Macs by layers sees
// them. Calls come in the order the model encodes its work, and the Macs apply
// them in that order. A pass's rows travel to the stages and their state after
// the last stage comes back into the same buffers; the call waits for it on the
// CPU, never inside a GPU wait, so a slow network cannot trip the GPU's timeout.
class Remote : public kv::PageMirror {
public:

  // One pass of `rows` rows: x, y and inj of xb, yb and ib bytes a row, and a
  // decode step's layout (lane_cap, then `layout`: its rows' SplashTreeRow
  // entries and one SplashLaneRows). True once the stages' rows are back in
  // the buffers, false once they are lost (the rows are then garbage; lost()
  // says why).
  // A decode step (`lanes` lanes) sends its tree rows and then `lanes`
  // split::StageLane entries as `layout`; a prompt chunk is one sequence,
  // `seq`, from `pos`, with no layout.
  // `captures` is the draft's captured rows: each of the `capture_layers`
  // (trunk ids of the capture slots `capture_slots` the stage fills) has
  // `spans` rows ranges in the captured hidden rows, a row of `capture_row`
  // bytes a layer: `source` is the stage's chunk row, `dest` the head's
  // captured row, `rows` their count. The stage's runs of those layers are
  // sent back and written at `dest`, slot `capture_slots[at]` of the
  // captured hidden rows (`captures_row_width` bytes a row).
  virtual bool pass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, int lanes,
                    const void *layout, size_t layout_bytes, void *x, void *y, void *inj, size_t xb, size_t yb,
                    size_t ib,
                    std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                    std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                    size_t captures_row_width) = 0;
  // Sends a prompt chunk whose rows the head does not read back, and returns
  // once they are written: the stage runs it while the head runs its next
  // chunk. Its failure is found by a later message (lost()). The rows it
  // captures, as pass's, are in `captures` once the prompt's next pass is
  // back: `captures` stays valid until then.
  virtual bool postChunk(int seq, int pos, int rows, const void *x, const void *y, const void *inj, size_t xb,
                         size_t yb, size_t ib, std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                         std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                         size_t captures_row_width) = 0;
  // A decode step's accepted paths: the rows each of its lanes retained (a
  // mask a lane, in the step's lane order, metal/abi/VerifyTree.h), which the
  // stages' commit writes.
  virtual void commit(std::span<const uint32_t> retainedRows) = 0;
  virtual int newSeq(int limit) = 0;            // the sequence's id on the stages
  virtual int grow(int seq, int need) = 0;      // the positions they hold, or -1
  virtual void dropKv(int seq) = 0;
  virtual void reset(int seq) = 0;
  // The physical pages of a sequence's K/V, which the stages keep under the
  // same ids: before each of its passes, list 0 its blocks' base pages and
  // list `unit` the unit-th page of each block's window unit (kv::Layout::
  // windowUnitPages), kv::kAbsentPage where the window passed it. `checked`
  // has them verify that they hold what a pass reads.
  virtual void table(int seq, uint32_t unit, std::span<const uint32_t> pages, bool checked) = 0;
  // The stages' part of a state the head caches (StageState): saved as the
  // sequence reaches `tokens`, in the pass or commit sent next or, where the
  // sequence stands there, at once. restore() is false where a stage does not
  // hold it, which leaves the sequence to start over.
  virtual uint32_t newState() = 0;
  virtual void save(int seq, uint32_t state, uint32_t tokens) = 0;
  virtual bool restore(int seq, uint32_t state, uint32_t tokens) = 0;
  virtual void dropState(uint32_t state) = 0;
  virtual void flush(int seq, int n_pend) = 0;
  virtual void rope(int seq, int rope_n, int rope_delta, const int32_t *table) = 0;
  // Why the stages no longer answer, or "" while they do.
  virtual std::string lost() const = 0;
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

// The Remote of one connection to the first stage, which passes each message
// around the ring and back (the stage server, server/stage_server.py).
class SocketRemote final : public Remote {
public:
  explicit SocketRemote(int fd) : fd_(fd) {}
  SocketRemote() = default;
  ~SocketRemote() override;

  // Opens a TCP connection to host:port (a stage's listening port), the
  // engine's own since the server hands it no descriptor. Returns why not, or
  // "" once connected.
  std::string connect(const std::string &host, const std::string &port);
  // The head's HELLO to its stages: its wire's version and the digest of its
  // model files (both Macs run the same ones), and the layers it assigns
  // ([lo, hi) runs, its own first). Returns the first stage's answer as the
  // stages describe themselves, or why the split cannot be made.
  std::string hello(std::string_view digest, std::span<const std::pair<uint32_t, uint32_t>> assignment);

  bool pass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, int lanes, const void *layout,
            size_t layout_bytes, void *x, void *y, void *inj, size_t xb, size_t yb, size_t ib,
            std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
            std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
            size_t captures_row_width) override;
  bool postChunk(int seq, int pos, int rows, const void *x, const void *y, const void *inj, size_t xb, size_t yb,
                 size_t ib, std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                 std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                 size_t captures_row_width) override;
  void commit(std::span<const uint32_t> retainedRows) override;
  int newSeq(int limit) override { return control(split::kNewSeq, -1, 0, 0, limit, 0); }
  int grow(int seq, int need) override { return control(split::kGrow, seq, 0, 0, need, 0); }
  void dropKv(int seq) override { control(split::kDropKv, seq, -1, 0, 0, 0); }
  void reset(int seq) override { control(split::kReset, seq, -1, 0, 0, 0); }
  void table(int seq, uint32_t unit, std::span<const uint32_t> pages, bool checked) override;
  uint32_t newState() override { return nextState_++; }
  void save(int seq, uint32_t state, uint32_t tokens) override;
  bool restore(int seq, uint32_t state, uint32_t tokens) override {
    return control(split::kRestore, seq, int(tokens), 0, int(state), 0) == 0;
  }
  void dropState(uint32_t state) override { post(split::kDropState, 0, state, {}); }
  void copied(std::span<const kv::PageCopy> copies) override;
  void cleared(std::span<const uint32_t> pages) override { post(split::kCleared, 0, 0, std::as_bytes(pages)); }
  void released(uint32_t first, uint32_t pages) override;
  void flush(int seq, int n_pend) override { control(split::kFlush, seq, -1, n_pend, 0, 0); }
  void rope(int seq, int rope_n, int rope_delta, const int32_t *table) override;
  std::string lost() const override;

private:
  int control(split::Op op, int seq, int pos, int n_pend, int a, int b);
  // A note the engine thread leaves while a pass may be waiting for its
  // answer: it goes out before the next message, in the order left.
  void post(split::Op op, uint32_t pos, uint32_t a, std::span<const std::byte> payload);
  // The rest assume mutex_ is held. Writes the notes left, then one of its own.
  bool sendPosted();
  bool note(split::Op op, int seq, uint32_t pos, uint32_t a, uint32_t b, std::span<const std::byte> payload);
  // Reads the oldest quiet chunk's answer, if any is owed.
  bool readOwed();
  // Reads every owed answer, in order.
  bool settle();
  // Where a pass's captured rows go in the head's captured hidden rows.
  struct Captures final {
    std::vector<uint32_t> slots;
    std::vector<split::CaptureSpan> spans;
    uint8_t *rows = nullptr;
    size_t row = 0, rowWidth = 0;
    [[nodiscard]] size_t bytes() const;
  };
  // Reads the captured rows of an answer, layer by layer, each span's rows.
  bool readCaptures(const Captures &captures);
  bool exchange(const split::Header &sent, const void *payload, void *back, size_t bytes);

  int fd_ = -1;
  mutable std::mutex mutex_;
  uint32_t next_id_ = 1;
  std::string lost_;
  std::vector<Captures> kept_; // the quiet chunks' the stage keeps for the prompt's next pass, in order
  // A page list of a sequence as its stage holds it, and whether it is checked.
  struct Table final {
    std::vector<uint32_t> pages;
    bool checked = false;
  };
  std::vector<std::vector<Table>> tables_; // by sequence, then list
  std::atomic<uint32_t> nextState_{1};
  std::mutex postedMutex_;
  std::vector<uint8_t> posted_;
  bool forgetTables_ = false; // pages went since the notes last did: the stage may hold no memory under a list's ids
  std::deque<uint32_t> owed_; // the quiet chunks whose answers are not read yet, oldest first
};

} // namespace splash::model
