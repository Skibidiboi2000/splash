#pragma once

#include "model/SplitWire.hpp"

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
class Remote {
public:
  virtual ~Remote() = default;

  // One pass of `rows` rows: x, y and inj of xb, yb and ib bytes a row, and a
  // decode step's layout (lane_cap, then `layout`: its rows' SplashTreeRow
  // entries and one SplashLaneRows). True once the stages' rows are back in
  // the buffers, false once they are lost (the rows are then garbage; lost()
  // says why).
  // `captures` is the draft's captured rows: each of the `capture_layers`
  // (trunk ids of the capture slots `capture_slots` the stage fills) has
  // `spans` rows ranges in the captured hidden rows, a row of `capture_row`
  // bytes a layer: `source` is the stage's chunk row, `dest` the head's
  // captured row, `rows` their count. The stage's runs of those layers are
  // sent back and written at `dest`, slot `capture_slots[at]` of the
  // captured hidden rows (`captures_row_width` bytes a row).
  virtual bool pass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, const void *layout,
                    size_t layout_bytes, void *x, void *y, void *inj, size_t xb, size_t yb, size_t ib,
                    std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
                    std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
                    size_t captures_row_width) = 0;
  // A decode step's accepted path: the rows it retained (a mask,
  // metal/abi/VerifyTree.h), which the stages' commit writes.
  virtual void commit(int seq, uint32_t retainedRows) = 0;
  virtual int newSeq(int limit) = 0;            // the sequence's id on the stages
  virtual int grow(int seq, int need) = 0;      // the positions they hold, or -1
  virtual void dropKv(int seq) = 0;
  virtual void reset(int seq) = 0;
  virtual int newCheckpoint() = 0;
  virtual void save(int seq, int ckpt, int pos) = 0;
  virtual void restore(int seq, int ckpt) = 0;
  virtual void flush(int seq, int n_pend) = 0;
  virtual void rope(int seq, int rope_n, int rope_delta, const int32_t *table) = 0;
  // Why the stages no longer answer, or "" while they do.
  virtual std::string lost() const = 0;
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

  bool pass(split::Op kind, int seq, int pos, int rows, int n_pend, int lane_cap, const void *layout,
            size_t layout_bytes, void *x, void *y, void *inj, size_t xb, size_t yb, size_t ib,
            std::span<const uint32_t> capture_layers, std::span<const uint32_t> capture_slots,
            std::span<const split::CaptureSpan> capture_spans, void *captures, size_t capture_row,
            size_t captures_row_width) override;
  void commit(int seq, uint32_t retainedRows) override {
    control(split::kCommit, seq, -1, 0, int(retainedRows), 0);
  }
  int newSeq(int limit) override { return control(split::kNewSeq, -1, 0, 0, limit, 0); }
  int grow(int seq, int need) override { return control(split::kGrow, seq, 0, 0, need, 0); }
  void dropKv(int seq) override { control(split::kDropKv, seq, -1, 0, 0, 0); }
  void reset(int seq) override { control(split::kReset, seq, -1, 0, 0, 0); }
  int newCheckpoint() override { return control(split::kNewCkpt, -1, 0, 0, 0, 0); }
  void save(int seq, int ckpt, int pos) override { control(split::kSave, seq, pos, 0, ckpt, 0); }
  void restore(int seq, int ckpt) override { control(split::kRestore, seq, -1, 0, ckpt, 0); }
  void flush(int seq, int n_pend) override { control(split::kFlush, seq, -1, n_pend, 0, 0); }
  void rope(int seq, int rope_n, int rope_delta, const int32_t *table) override;
  std::string lost() const override;

private:
  int control(split::Op op, int seq, int pos, int n_pend, int a, int b);
  bool exchange(const split::Header &sent, const void *payload, void *back, size_t bytes);

  int fd_ = -1;
  mutable std::mutex mutex_;
  uint32_t next_id_ = 1;
  std::string lost_;
};

} // namespace splash::model
