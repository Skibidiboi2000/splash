#include "model/QwenTarget.hpp"

#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>

// A model split across Macs by layers: what a head and a stage of any family
// that splits (QwenTarget::splitRowBytes) share.
namespace splash::model {

void QwenTarget::setSplit(uint32_t lo, uint32_t hi, std::shared_ptr<Remote> remote) {
  const uint32_t layers = geometry_.layers;
  if (lo > hi || hi > layers)
    throw std::invalid_argument("a split's layers are a run of the model's");
  if ((lo || hi != layers) && !splitRowBytes().total())
    throw std::invalid_argument("this model's target does not split across Macs");
  if (lo != 0 && remote)
    throw std::invalid_argument("a stage (layers after the head's) sends nothing on");
  if (lo == 0 && hi < layers && !remote)
    throw std::invalid_argument("a head with layers left over needs the Macs that run them");
  lo_ = lo;
  hi_ = hi;
  remote_ = std::move(remote);
}

// The rows the head sent into the step's own before the layers run.
void QwenTarget::addStageRowsIn(const PrefillStep &step, const SplitBuffers &rows) const {
  const SplitRowBytes bytes = splitRowBytes();
  step.graph.host([rows, bytes, count = size_t{step.rows}, in = stageIn_] {
    std::memcpy(rows.stream.contents(), in.x, count * bytes.stream);
    if (bytes.hidden) std::memcpy(rows.hidden.contents(), in.y, count * bytes.hidden);
    if (bytes.injection) std::memcpy(rows.injection.contents(), in.inj, count * bytes.injection);
  });
}

// The state after the layers out, once the command has run them: a prompt
// chunk's stream alone. Then the draft's captures of this run's layers, which
// its head's draft reads: each capture layer's rows of every span, in capture
// slot order (the head's wire carries the spans).
void QwenTarget::addStageRowsOut(const PrefillStep &step, const SplitBuffers &rows) const {
  const SplitRowBytes bytes = splitRowBytes();
  step.graph.host([rows, bytes, count = size_t{step.rows}, prefill = !step.decode, out = stageOut_] {
    std::memcpy(out.x, rows.stream.contents(), count * bytes.stream);
    if (prefill) return;
    if (bytes.hidden) std::memcpy(out.y, rows.hidden.contents(), count * bytes.hidden);
    if (bytes.injection) std::memcpy(out.inj, rows.injection.contents(), count * bytes.injection);
  });
  if (stageCaptureLayers_.empty() || stageCaptureSpans_.empty()) return;
  // Rows the chunk was not told to capture would go back as whatever the arena
  // held, and the head's draft would only accept less.
  if (!step.decode && step.sequences.front().captureCount != stageCaptureSpans_.size())
    throw std::logic_error("a split's stage captures other rows than its head asked for");
  const metal::MetalBuffer captured = step.decode ? stageDecodeCaptured_ : step.buffers.captured;
  // Nothing to copy where the pass holds no captured rows (its chunk captures
  // none: the arena's view is empty).
  if (!captured.contents() || !stageOut_.captures) return;
  // The captured rows are a row of every capture's hidden values: slot s of
  // row r at r * capturedHiddenSize + s * hiddenSize, a slot for every layer
  // the draft reads, those before this run too.
  step.graph.host([captured, out = stageOut_.captures, width = geometry_.hiddenSize,
                   rowWidth = geometry_.capturedHiddenSize(), slots = stageCaptureSlots_, spans = stageCaptureSpans_] {
    const auto *source = static_cast<const uint8_t *>(captured.contents());
    auto *destination = static_cast<uint8_t *>(out);
    uint32_t outRow = 0;
    for (const uint32_t slot : slots)
      for (const split::CaptureSpan &span : spans)
        for (uint32_t row = 0; row < span.rows; ++row)
          std::memcpy(destination + uint64_t(outRow++) * width * sizeof(uint16_t),
                      source + (uint64_t(span.dest + row) * rowWidth + uint64_t(slot) * width) * sizeof(uint16_t),
                      uint64_t(width) * sizeof(uint16_t));
  });
}

// The head's hop: the command signals an event once its work is done, the
// host step waits for that on the CPU, sends the rows' state to the stages
// and writes theirs back into the same buffers.
void QwenTarget::addHop(PrefillStep &step, const SplitBuffers &state) const {
  const std::shared_ptr<Remote> remote = remote_;
  void *x = state.stream.contents();
  void *y = state.hidden ? state.hidden.contents() : nullptr;
  void *inj = state.injection ? state.injection.contents() : nullptr;
  const int rows = static_cast<int>(step.rows);
  const SplitRowBytes bytes = splitRowBytes();
  const size_t xb = step.rows * bytes.stream, yb = step.rows * bytes.hidden, ib = step.rows * bytes.injection;
  const split::Op kind = step.decode ? split::kStep : split::kPrefill;
  // The rows' first logical position: the chunk's committed tokens (a
  // sequence's rowBegin is its offset in the chunk, not its position).
  const int pos = step.chunks.empty() ? 0 : static_cast<int>(step.chunks.front().committed_tokens);
  // A prompt chunk is one request's: its stage sequence.
  const int seq = !step.decode && !step.sequences.empty() ? static_cast<int>(step.sequences.front().stage) : 0;
  const int n_pend = step.decode ? static_cast<int>(step.decode->step.rows) : 0;
  // A decode step's layout: its lane cap and the rows' tree and lane layout,
  // which the draft's selector wrote on the device, for the stage's kernels.
  const int lane_cap = step.decode ? static_cast<int>(step.decode->step.laneCap) : 0;
  const metal::MetalBuffer tree = step.decode ? step.decode->tree : metal::MetalBuffer{};
  const metal::MetalBuffer laneRows = step.decode ? step.buffers.laneRows : metal::MetalBuffer{};
  const size_t tree_bytes = step.decode ? size_t(rows) * sizeof(SplashTreeRow) : 0;
  // A decode step's lanes: each its stage sequence and first row's position,
  // and its rows' place among the step's, which the draft's selector wrote on
  // the device (the lane rows, in lane order).
  const int lanes = step.decode ? static_cast<int>(step.decode->step.lanes) : 0;
  std::vector<uint32_t> lane_seqs, lane_positions;
  for (int lane = 0; lane < lanes; ++lane) {
    lane_seqs.push_back(step.sequences[size_t(lane)].stage);
    lane_positions.push_back(static_cast<uint32_t>(step.chunks[size_t(lane)].committed_tokens));
  }
  const size_t layout_bytes = tree_bytes + size_t(lanes) * sizeof(split::StageLane);
  // The draft's captures of the stages' layers: their slots' rows, the head's
  // own capture buffer's, which the hop fills back. A Qwen4 draft reads the
  // mix the layer after an id reads (draftReadsNextMix), so id `d` is
  // captured by layer `d + 1`: an id whose capturing layer runs on a stage
  // (`captureLayer(d) >= hi_`) is captured there and comes back in the hop's
  // reply.
  std::vector<uint32_t> capture_layers, capture_slots;
  for (size_t slot = 0; slot < stageCaptureIds_.size(); ++slot) {
    const uint32_t id = stageCaptureIds_[slot];
    const uint32_t layer = captureLayer(id);
    if (layer >= hi_ && layer < geometry_.layers) {
      capture_layers.push_back(id);
      capture_slots.push_back(uint32_t(slot));
    }
  }
  // The spans of the head's captured rows the stages fill: a decode step's
  // rows from row 0, a prompt chunk's from its sequences' captures (each its
  // chunk row and the destination row of the head's captured rows).
  std::vector<split::CaptureSpan> capture_spans;
  if (!capture_layers.empty()) {
    if (step.decode) {
      capture_spans.push_back({0, 0, uint32_t(rows)});
    } else {
      for (const QwenTargetPrefillSequence &sequence : step.sequences)
        for (uint32_t c = 0; c < sequence.captureCount; ++c) {
          const QwenTargetPrefillCapture &capture = sequence.captures[c];
          if (capture.rows) capture_spans.push_back({capture.sourceStart, capture.destinationStart, capture.rows});
        }
    }
  }
  const metal::MetalBuffer captured = step.decode ? step.decode->capturedTargetHidden
                                                  : step.buffers.captured;
  const size_t capture_row = size_t(geometry_.hiddenSize) * sizeof(uint16_t);
  const size_t captures_row_width = size_t(geometry_.capturedHiddenSize()) * sizeof(uint16_t);
  void *captures = captured.contents();
  // A prompt chunk whose final hidden nobody reads: the stage's answer is
  // empty, so the head need not wait for it. The captures of a chunk before
  // its command's last come with that one's, before the draft reads any.
  const bool quiet =
      !step.decode && (capture_spans.empty() || !step.last) && std::ranges::none_of(step.sequences, &QwenTargetPrefillSequence::readsFinal);
  // Each sequence's page lists as the pass reads them, its base pages' and its
  // window pages', and the states it reaches.
  struct Sequence final {
    int seq;
    bool checked;
    std::vector<std::vector<uint32_t>> lists;
    std::vector<QwenTargetStageSave> saves;
  };
  auto held = std::make_shared<std::vector<Sequence>>();
  for (const QwenTargetPrefillSequence &sequence : step.sequences) {
    std::vector<std::vector<uint32_t>> lists{{sequence.stagePages.begin(), sequence.stagePages.end()}};
    lists.insert(lists.end(), sequence.stageWindows.begin(), sequence.stageWindows.end());
    held->push_back({int(sequence.stage), sequence.stageChecked, std::move(lists), sequence.stageSaves});
  }
  const auto exchange = [remote, held, kind, seq, pos, rows, n_pend, lane_cap, lanes, lane_seqs, lane_positions, tree,
                         laneRows, tree_bytes, layout_bytes, x, y, inj, xb, yb, ib, capture_layers, capture_slots,
                         capture_spans, captures, capture_row, captures_row_width, quiet] {
    for (const Sequence &sequence : *held) {
      for (uint32_t unit = 0; unit < sequence.lists.size(); ++unit)
        remote->table(sequence.seq, unit, sequence.lists[unit], sequence.checked);
      for (const QwenTargetStageSave &save : sequence.saves) remote->save(sequence.seq, save.state, save.tokens);
    }
    if (quiet) {
      if (!remote->postChunk(seq, pos, rows, x, y, inj, xb, yb, ib, capture_layers, capture_slots, capture_spans,
                             captures, capture_row, captures_row_width))
        std::fprintf(stderr, "HOP-FAIL %s\n", remote->lost().c_str());
      return;
    }
    std::vector<uint8_t> layout(layout_bytes);
    if (tree_bytes) std::memcpy(layout.data(), tree.contents(), tree_bytes);
    for (int lane = 0; lane < lanes; ++lane) {
      SplashLaneRows span{};
      std::memcpy(&span, static_cast<const uint8_t *>(laneRows.contents()) + size_t(lane) * sizeof span, sizeof span);
      const split::StageLane entry{lane_seqs[size_t(lane)], lane_positions[size_t(lane)], span.first, span.rows};
      std::memcpy(layout.data() + tree_bytes + size_t(lane) * sizeof entry, &entry, sizeof entry);
    }
    if (!remote->pass(kind, seq, pos, rows, n_pend, lane_cap, lanes, layout.data(), layout.size(), x, y, inj, xb, yb,
                      ib,
                      capture_layers, capture_slots, capture_spans, captures, capture_row, captures_row_width))
      std::fprintf(stderr, "HOP-FAIL %s\n", remote->lost().c_str());
  };
  if (step.decode && decodeHop_) {
    *decodeHop_ = {step.graph.cut(), exchange};
    return;
  }
  // The host step runs while the GPU is held at the wait: its work waits for
  // the GPU's own signal (the event's notify), then does the hop, and the
  // dispatches after it (the reply's) wait for the work to return.
  if (!hopEvent_) hopEvent_ = backend_.newSharedEvent();
  const uint64_t value = ++hopValue_;
  const metal::SharedEvent event = hopEvent_;
  step.graph.signal(event, value);
  step.graph.host([event, value, exchange] {
    std::mutex mutex;
    std::condition_variable reached;
    bool signaled = false;
    event.notify(value, [&mutex, &reached, &signaled] {
      std::lock_guard<std::mutex> lock(mutex);
      signaled = true;
      reached.notify_all();
    });
    {
      std::unique_lock<std::mutex> lock(mutex);
      reached.wait(lock, [&signaled] { return signaled; });
    }
    exchange();
  });
}

} // namespace splash::model
