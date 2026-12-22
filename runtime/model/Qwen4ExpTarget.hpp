#pragma once

// The Qwen4 architecture's target (model/Qwen4Exp.hpp): its layers over the
// blocks every Qwen target shares (model/QwenTarget.hpp). Every block reads
// the mix of the fp32 residual streams and adds its output back to each
// stream; the PLE layer adds its gated n-gram values before its mixer's mix;
// the full-attention layers attend through the blocks their QSA indexer
// selects; and the head reads the final mix without a norm. Its step scratch
// and the inputs it makes of a step's tokens are Qwen4Steps'.

#include "model/Qwen4Steps.hpp"
#include "model/QwenTarget.hpp"
#include "model/Remote.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::model {

struct Qwen4ExpWeights;
struct Qwen4ExpLayerWeights;
struct Qwen4HyperWeights;
struct Qwen4IndexerWeights;

class Qwen4ExpTarget final : public QwenTarget {
public:
  // A target whose prefill commands run up to `prefillChunks` chunks.
  Qwen4ExpTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                 const ops::ExecutionPlans &operators, uint32_t prefillChunks);

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  void writeScratchConstants() override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  void addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                        metal::MetalBuffer captured) const override;
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                         std::span<const uint32_t> path) override;
  void startVerifyReads() override;
  // The hidden rows are the final mix, which the head reads as they are.
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;
  // The GPU hashes the verify rows' PLE rows, and when the table streams a
  // host step of the command stages them, after the hash and beside the
  // verify's work up to the gather that reads them.
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const override;
  // Each lane's PLE history and QSA pending keys after its accepted path, and
  // in every attention layer the blocks the path completes into the lane's
  // QSA index, from the convolution inputs, raw keys and block keys its
  // verify wrote of its block.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  // A decode capture's PLE history and QSA pending keys: the commit's
  // dispatches over the lane's path's first rows alone, which write no
  // index (the lane's commit writes its blocks), beside the GDN state's fold.
  [[nodiscard]] bool foldsState() const noexcept override { return true; }
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;

  // The PLE rows of a lane's rows of the last step, each row's heads' in
  // order.
  [[nodiscard]] std::vector<uint32_t> verifyTableRows(const ops::LaneRows &rows) const override;

  // ---- a model split across Macs by layers ----
  // This Mac holds trunk layers [lo, hi); the head (lo 0) keeps the
  // embedding, the PLE block, the final mix and the head, and sends the rows'
  // state to the other Macs at the end of its layers, where they run theirs
  // and send it back (remote, null on a stage and on a Mac that runs alone).
  void setSplit(uint32_t lo, uint32_t hi, std::shared_ptr<Remote> remote);
  // The stages a head sends its rows to: none on a stage or a Mac alone.
  [[nodiscard]] const std::shared_ptr<Remote> &splitRemote() const noexcept { return remote_; }
  // A stage's draft captures of the layers it runs, which its head's draft
  // reads: the rows after them go back to the head after the pass's state,
  // one slot's rows per capture layer, in capture slot order.
  void setStageCaptures(std::span<const uint32_t> layers, std::span<const uint32_t> slots) {
    stageCaptureLayers_.assign(layers.begin(), layers.end());
    stageCaptureSlots_.assign(slots.begin(), slots.end());
  }
  // The spans of a stage's pass whose rows are captured and sent back.
  void setStageCaptureSpans(std::span<const split::CaptureSpan> spans) {
    stageCaptureSpans_.assign(spans.begin(), spans.end());
  }
  // The trunk's layer ids the draft reads, its capture slots' (the draft
  // layout's, DFlashDraftLayout::targetLayers), which the hop sends the
  // stages past this Mac's run.
  void setStageCaptureIds(std::span<const uint32_t> ids) { stageCaptureIds_.assign(ids.begin(), ids.end()); }
  // The trunk layers whose mixes this Mac captures for the draft: a
  // draftReadsNextMix family's draft reads the mix of the layer after an id,
  // so id `d` is captured by layer `d + 1` (the head's layer 19's mix by
  // layer 20, on a stage); any other family's by the id's own layer.
  [[nodiscard]] uint32_t captureLayer(uint32_t id) const noexcept {
    return geometry_.draftReadsNextMix ? id + 1 : id;
  }
  [[nodiscard]] uint32_t layerLo() const noexcept { return lo_; }
  [[nodiscard]] uint32_t layerHi() const noexcept { return hi_; }
  // A head's hand-off in a decode graph that runs as two commands: where the
  // graph is cut, and the exchange with the stage between the two, which
  // blocks until the stage's rows are in the step's buffers and may run on
  // any thread. Without a place for it (null) the hop is a host step.
  struct DecodeHop final {
    metal::CommandGraph::Cut cut{};
    std::function<void()> exchange{};
  };
  void deferDecodeHop(DecodeHop *hop) noexcept { decodeHop_ = hop; }
  // The group of lanes the decode steps built from here on belong to
  // (QwenTargetGeometry::decodeGroups).
  void useDecodeGroup(uint32_t group) { steps_.useDecodeGroup(group); }
  // The first trunk layer this Mac holds, lo (QwenTarget::heldLo).
  [[nodiscard]] uint32_t heldLo() const noexcept override { return lo_; }
  // A head's final hidden of its last pass, which its mix wrote after the hop
  // (addPrefillExperts): rows of the hidden size.
  [[nodiscard]] metal::MetalBuffer splitFinalHidden() const;
  // The rows the head sent, x, y and inj of `rows` rows, into the step's
  // scratch (`scratch`: the prefill chunk's or the verify step's) before the
  // layers run, and the state after them out (a prefill's x alone, its last
  // block's injection applied) once the command has run them.
  void stageRowsIn(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rows, const void *x,
                   const void *y, const void *inj);
  void stageRowsOut(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rows, bool prefill, void *x,
                    void *y, void *inj);
  // A stage's next pass: where its rows come from and where they go, the
  // wire's buffers (set by the stage's runtime before it encodes the pass).
  struct StageRows {
    const void *x = nullptr;
    const void *y = nullptr;
    const void *inj = nullptr;
  };
  struct StageResult {
    void *x = nullptr;
    void *y = nullptr;
    void *inj = nullptr;
    // The rows of the draft's captures of this run's layers (a row of every
    // capture's hidden values), one capture layer a slot, in order.
    void *captures = nullptr;
  };
  // A stage's decode step captures into the decode arena's rows, which it
  // holds for its pass's end (setStageRows' out.captures reads them).
  void setStageDecodeCaptured(metal::MetalBuffer rows) { stageDecodeCaptured_ = std::move(rows); }
  void setStageRows(StageRows in, StageResult out) {
    stageIn_ = in;
    stageOut_ = out;
  }
  // The bytes of one row the split's wire carries: the residual streams, the
  // block output and the injection weights.
  [[nodiscard]] size_t splitRowBytes() const noexcept {
    return splitStreamBytes() + splitHiddenBytes() + splitInjectionBytes();
  }
  [[nodiscard]] size_t splitStreamBytes() const noexcept {
    return size_t(geometry_.streamWidth()) * sizeof(float);
  }
  // The block output (Qwen4Scratch::branch) is bf16 rows of the hidden size.
  [[nodiscard]] size_t splitHiddenBytes() const noexcept { return size_t(geometry_.hiddenSize) * sizeof(uint16_t); }
  [[nodiscard]] size_t splitInjectionBytes() const noexcept {
    return size_t(geometry_.hyperConnections) * sizeof(float);
  }

private:
  // The shared prefill's layer loop runs the family's (QwenTarget::addPrefillLayers).
  friend class QwenTarget;

  // A step's family state: the shared one, its scratch, the QSA blocks each
  // prompt sequence's rows complete or each decode lane's rows may complete,
  // a decode step's lane table of its lanes' index tables, which every
  // attention layer's QSA reaches, where each attention layer's QSA index
  // sits in the extents the index tables reach, and a prefill command's last
  // step's PLE rows its stage reads ahead (Qwen4Steps::readAhead).
  struct PrefillStep : QwenTarget::PrefillStep {
    Qwen4Scratch scratch{};
    std::vector<Qwen4Blocks> blocks{};
    Qwen4LaneBlocks laneBlocks{};
    ops::LaneTable indexTables{};
    std::span<const uint32_t> indexOffsets{};
    uint32_t rangeFirst = 0;
    uint32_t rangeEnd = 0;
    std::vector<uint32_t> readAhead{};
  };
  // The family's prefill layers. The streams start as the embedding's rows;
  // every MoE adds its rows to zeros into the branch the next mix adds to the
  // streams; the final mix goes into buffers.hidden[1], a decode step's into
  // its final hidden (QwenTargetDecodeBuffers::finalHidden).
  void addPrefillBegin(PrefillStep &step) const;
  [[nodiscard]] bool attends(uint32_t index) const;
  void addPrefillLayer(PrefillStep &step, uint32_t index) const;
  // The PLE history a state captured `capture.row` rows into a sequence
  // holds: the history of `auxiliaryIn` advanced by those rows of the
  // sequence's convolution inputs from `rowBegin` of the chunk's scratch.
  void addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                         metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const;
  void addPrefillExperts(PrefillStep &step, uint32_t index) const;
  // A head's hand-off after its last layer (addPrefillExperts).
  void addHop(PrefillStep &step) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  // A step's mix of the streams through `hyper` into `output` and, when it
  // injects, the injection weights into the step's scratch; with `combines`,
  // its norm first adds the block output before it (the step's branch, by the
  // injection weights before it) into the streams. Its projections read the
  // tables its norm and low step write as their plans take them, its down
  // projection applying the low step itself where it can, and the mix
  // writes `output` in `next`, the layout the projection that reads it first
  // takes (the returned input).
  ops::PreparedInput addMix(PrefillStep &step, const Qwen4HyperWeights &hyper, metal::MetalBuffer output,
                            bool combines, ops::LinearInput next = ops::LinearInput::Plain) const;
  // Whether layer application `index`'s FFN output joins the streams in the
  // norm of the mix after it (addMix's `combines`), as a mixer's always does,
  // rather than in a combine of its own: in a decode step or a single-chunk
  // prefill within the same layer range (or ending at the last layer), unless
  // something reads the streams before that mix (the next application's PLE
  // gate or loop steps, the draft's capture of the layer's stream mean). A
  // multi-chunk prefill group's chunks share the branch (Qwen4Steps), which
  // the next chunk's experts overwrite before the layer after reads it.
  [[nodiscard]] bool defersCombine(const PrefillStep &step, uint32_t index) const;
  // The QSA of the attention layer the step reaches next: the indexer's
  // projections of the step's rows; a prompt sequence's blocks its rows
  // complete into its index and its pending keys after them, or a verify
  // lane's block key of each block a row's path completes, which the commit
  // writes into the index once the lane accepts that path (addStateCommit);
  // a sequence or lane whose rows attend more blocks than they keep then
  // selects theirs, and returns the block lists its attention attends
  // through (none for rows that keep every block).
  [[nodiscard]] std::vector<ops::AttentionBlocks> addPrefillQsa(PrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const;
  [[nodiscard]] std::vector<ops::AttentionBlocks> addDecodeQsa(PrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const;
  // The PLE layer's `count` rows into scratch.pleRows: from the table by
  // scratch.pleIndices, or, when the table streams, from the rows staged by
  // scratch.pleSlots, with the table's own gather.
  void addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const;
  // A looped layout's adapter steps before layer application `index`
  // (model/Qwen4Loop.hpp), a function of the application alone: the loop's
  // first application keeps the streams as the anchor; in a pass after the
  // first, its first layer's runs the entry and a mixer layer's its mixer.
  void addLoop(PrefillStep &step, uint32_t index) const;
  // Whether addLoop adds steps before application `index`, which read and
  // write the streams.
  [[nodiscard]] bool loops(uint32_t index) const;
  // The rows of `delta` (fp32 [streams][hidden]) of an adapter projection of
  // bf16 `input`, through the step's mix rows.
  void addLoopProjection(PrefillStep &step, metal::MetalBuffer input, const ops::Projection &down,
                         const ops::Projection &up) const;

  const Qwen4ExpWeights &weights_;
  // Each layer application's weight layer (Qwen4ExpLayout::loop), every layer
  // its own without a loop.
  std::vector<const Qwen4ExpLayerWeights *> applications_;
  // The step scratch and the inputs the target makes of a step's tokens.
  Qwen4Steps steps_;
  // The split (setSplit): the layers held here, and the other Macs of a head.
  uint32_t lo_ = 0;
  uint32_t hi_ = 0;
  std::shared_ptr<Remote> remote_;
  DecodeHop *decodeHop_ = nullptr;
  // A stage's capture layers of its run (setStageCaptures), ascending, with
  // each one's capture slot among the trunk's, and the decode arena's captured
  // hidden rows of a stage's decode step.
  std::vector<uint32_t> stageCaptureLayers_;
  std::vector<uint32_t> stageCaptureSlots_;
  std::vector<uint32_t> stageCaptureIds_;
  // The rows a stage's pass captures and sends back: its chunks' rows at
  // their source rows, each landing at the head's destination row.
  std::vector<split::CaptureSpan> stageCaptureSpans_;
  metal::MetalBuffer stageDecodeCaptured_;
  // The hop's event, which the GPU signals and the host step waits for, and
  // its last value (mutable: the hop runs inside a const layer step).
  mutable metal::SharedEvent hopEvent_{};
  mutable uint64_t hopValue_ = 0;
  // A head's final hidden of its last pass (splitFinalHidden), written by its
  // final mix after the hop.
  mutable metal::MetalBuffer splitFinalHidden_{};
  // A stage's rows of the next pass (setStageRows).
  StageRows stageIn_{};
  StageResult stageOut_{};
};

} // namespace splash::model
