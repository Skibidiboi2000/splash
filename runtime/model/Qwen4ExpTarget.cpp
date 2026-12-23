#include "model/Qwen4ExpTarget.hpp"

#include "metal/abi/BlockIndexer.h"
#include "model/Qwen4Exp.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/Lora.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

ops::HyperShape hyperShape(const QwenTargetGeometry &g) { return {g.hiddenSize, g.hyperConnections, g.hyperRank}; }
ops::NgramShape ngramShape(const QwenTargetGeometry &g) {
  return {g.hiddenSize, g.hyperConnections, g.pleConvolutionTaps, g.pleNgram};
}

// The QSA indexer's fp32 query and key projections of `rows` rows, oQh ones
// on the step's linear scratch (their rotated rows and split partials).
// Float segments can share a dispatch when the two take the same tile.
void addIndexerProjections(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                           const Qwen4IndexerWeights &indexer, metal::MetalBuffer query, metal::MetalBuffer key,
                           uint32_t rows, const ops::LinearScratch &scratch) {
  if (indexer.query.isTrellis()) {
    linear.addProjection(graph, input, indexer.query, query, rows, scratch);
    linear.addProjection(graph, input, indexer.key, key, rows, scratch);
    return;
  }
  const auto projection = [&](const ops::Projection &weights, metal::MetalBuffer output) {
    const auto &segments = weights.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("the QSA indexer projections are single float segments");
    return ops::FloatProjection{&segments.front(), std::move(output), weights.outputSize, 0,
                                linear.floatPlan(rows, segments.front())};
  };
  const std::array<ops::FloatProjection, 2> projections{projection(indexer.query, std::move(query)),
                                                        projection(indexer.key, std::move(key))};
  ops::addGgufFloat(graph, std::move(input), projections, rows, ops::FloatOutput::Float32);
}

// The QSA indexer's key projection alone when no row attends sparsely: skips
// the query projection (80% of indexer weight reads) and writes bf16 directly
// into `keys` for float weights, returning true when `keys` is already written.
bool addIndexerKeyProjection(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                             const Qwen4IndexerWeights &indexer, metal::MetalBuffer fp32Key,
                             metal::MetalBuffer bf16Keys, uint32_t rows, const ops::LinearScratch &scratch) {
  const auto &segments = indexer.key.blocks().segments;
  if (indexer.key.isTrellis()) {
    linear.addProjection(graph, input, indexer.key, fp32Key, rows, scratch);
    return false;
  }
  if (segments.size() != 1 || !segments.front().isFloat())
    throw std::invalid_argument("the QSA indexer projections are single float segments");
  const ops::QuantizedSegment &segment = segments.front();
  const ops::FloatPlan plan = linear.floatPlan(rows, segment);
  if (!segment.quantizedRows()) {
    ops::addGgufFloat(graph, std::move(input), segment, std::move(bf16Keys), rows, indexer.key.outputSize, 0,
                      ops::FloatOutput::BFloat16, plan);
    return true;
  }
  ops::addGgufFloat(graph, std::move(input), segment, std::move(fp32Key), rows, indexer.key.outputSize, 0,
                    ops::FloatOutput::Float32, plan);
  return false;
}

// Where each attention layer's QSA index sits in the extents of `kv` that
// index tables reach (kv::PageStorage::writeIndexEntries).
std::vector<uint32_t> indexOffsets(const kv::PageStorage &kv, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers; ++layer) result.push_back(kv.indexOffset(layer));
  return result;
}

// The draft's capture of a layer's output: the mean of its output streams,
// `rows` rows from row `sourceRow` of `streams`, into capture slot `slot` of
// the captured hidden rows from row `destinationRow`.
void addStreamCapture(metal::CommandGraph &graph, const QwenTargetGeometry &geometry, uint32_t slot,
                      metal::MetalBuffer streams, metal::MetalBuffer captured, uint32_t destinationRow,
                      uint32_t rows) {
  const uint32_t width = geometry.hiddenSize, capturedWidth = geometry.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
  ops::HyperConnection::addStreamMean(graph, std::move(streams), std::move(captured),
                                      {destinationRow, capturedWidth, slot * width}, hyperShape(geometry), rows);
}

} // namespace

Qwen4ExpTarget::Qwen4ExpTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                               metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                               uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights),
      steps_(weights, geometry_, backend, prefillChunks), hi_(geometry.layers) {
  setSplit(0, geometry.layers, nullptr);
  static_assert(Qwen4ExpLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  const LayerLoop loop = weights.layout.loop();
  // A stage holds a run of the layers: its vector begins at that run's first
  // (the loader's images), and an application of another layer is none (the
  // stage runs none of them).
  // The applications of the layers this Mac holds: from its run's first to
  // the model's last (a head holds the first ones and runs the rest over the
  // stages).
  const uint32_t first = weights.layout.heldLo(), last = weights.layout.heldHi();
  const uint32_t own = [&] {
    uint32_t count = 0;
    for (uint32_t application = 0; application < loop.applications(); ++application) {
      const uint32_t layer = loop.weightLayer(application);
      count += layer >= first && layer < last ? 1 : 0;
    }
    return count;
  }();
  if (weights.layers.size() != own || weights.loop.has_value() != weights.layout.looped())
    throw std::invalid_argument("Qwen4 weights do not match their layout's loop");
  applications_.resize(loop.applications());
  for (uint32_t application = 0; application < loop.applications(); ++application) {
    const uint32_t layer = loop.weightLayer(application);
    if (layer >= first && layer < last) applications_[application] = &weights.layers[layer - first];
  }
  // The applications this Mac holds, and the attention layers among them.
  requireLayers(last - first,
                static_cast<size_t>(std::ranges::count_if(applications_.begin() + first, applications_.begin() + last,
                                                         [](const Qwen4ExpLayerWeights *layer) {
                                                           return std::holds_alternative<QwenAttentionWeights>(
                                                               layer->mixer);
                                                         })));
  requireSharedAttention();
  requireDraftRows(false, false);
}

QwenTargetScratchBytes Qwen4ExpTarget::allocatedScratchBytes() const noexcept { return steps_.allocatedBytes(); }

metal::MetalBuffer Qwen4ExpTarget::splitFinalHidden() const { return splitFinalHidden_; }

void Qwen4ExpTarget::stageRowsIn(metal::CommandGraph &graph, const Qwen4Scratch &h, uint32_t rows, const void *x,
                                 const void *y, const void *inj) {
  // The step's scratch: the streams the layers read (fp32), the block output
  // (bf16) and the injection weights (fp32).
  const size_t xb = size_t(rows) * geometry_.streamWidth() * sizeof(float);
  const size_t yb = size_t(rows) * geometry_.hiddenSize * sizeof(uint16_t);
  const size_t ib = size_t(rows) * geometry_.hyperConnections * sizeof(float);
  graph.host([streams = h.streams, branch = h.branch, weights = h.weights, x, y, inj, xb, yb, ib] {
    std::memcpy(streams.contents(), x, xb);
    std::memcpy(branch.contents(), y, yb);
    std::memcpy(weights.contents(), inj, ib);
  });
}

void Qwen4ExpTarget::stageRowsOut(metal::CommandGraph &graph, const Qwen4Scratch &h, uint32_t rows, bool prefill,
                                  void *x, void *y, void *inj) {
  const size_t xb = size_t(rows) * geometry_.streamWidth() * sizeof(float);
  const size_t yb = size_t(rows) * geometry_.hiddenSize * sizeof(uint16_t);
  const size_t ib = size_t(rows) * geometry_.hyperConnections * sizeof(float);
  graph.host([streams = h.streams, branch = h.branch, weights = h.weights, x, y, inj, xb, yb, ib, prefill] {
    std::memcpy(x, streams.contents(), xb);
    if (prefill) return;  // a prefill's way back carries the streams alone
    std::memcpy(y, branch.contents(), yb);
    std::memcpy(inj, weights.contents(), ib);
  });
}

void Qwen4ExpTarget::setSplit(uint32_t lo, uint32_t hi, std::shared_ptr<Remote> remote) {
  const uint32_t layers = geometry_.layers;
  if (lo > hi || hi > layers)
    throw std::invalid_argument("a split's layers are a run of the model's");
  if (lo != 0 && remote)
    throw std::invalid_argument("a stage (layers after the head's) sends nothing on");
  if (lo == 0 && hi < layers && !remote)
    throw std::invalid_argument("a head with layers left over needs the Macs that run them");
  lo_ = lo;
  hi_ = hi;
  remote_ = std::move(remote);
}

std::vector<metal::MetalBuffer> Qwen4ExpTarget::scratchBuffers() const { return steps_.buffers(); }

void Qwen4ExpTarget::writeScratchConstants() { steps_.writeConstants(); }

std::vector<uint32_t> Qwen4ExpTarget::verifyTableRows(const ops::LaneRows &rows) const {
  return steps_.verifyPleRows(rows);
}

std::vector<metal::MetalBuffer> Qwen4ExpTarget::addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  const std::vector<uint32_t> offsets = indexOffsets(kv, geometry_.kvLayout.attentionLayers);
  // The inputs of the chunks' rows are written once, for their first layer.
  const bool begins = !layers.first;
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    planAttention(step);
    step.indexOffsets = offsets;
    step.rangeFirst = layers.first;
    step.rangeEnd = layers.end;
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      // A decode step's inputs are its lanes' (prepareVerifyLane,
      // addVerifyInput): the QSA blocks a lane's rows may complete from its
      // position.
      step.scratch = steps_.verifyScratch(geometry_.stepStorageRows());
      std::array<uint32_t, ExecutionLimits::maximumBatchWidth> positions{};
      std::vector<metal::MetalBuffer> indexTables;
      for (uint32_t lane = 0; lane < d->step.lanes; ++lane) {
        positions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
        indexTables.push_back(step.sequences[lane].indexTable);
      }
      step.laneBlocks = steps_.verifyBlocks(std::span(positions).first(d->step.lanes));
      step.indexTables = ops::laneTable({indexTables});
    } else {
      step.scratch = steps_.prefillScratch(index);
      step.blocks = begins ? steps_.preparePrefill(index, chunks[index]) : steps_.prefillBlocks(index, chunks[index]);
    }
    step.ffn = {.input = step.buffers.normalized,
                .residual = step.scratch.zeros,
                .output = step.scratch.branch,
                .scratch = step.buffers.moe};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
    }
  }
  // A split head's chunks run one after another, each handed to the stage at
  // the head's last layer.
  for (PrefillStep &step : steps) {
    step.stepMajor = remote_ && steps.size() > 1 && !step.decode;
    step.last = &step == &steps.back();
  }
  // In the pass that runs the PLE layer: a command's one chunk stages its
  // rows here, so that the work added before the PLE layer's gather runs
  // beside its stage (Qwen4Steps::addPrefillStage), and reads the next
  // command's rows ahead. Several chunks share one staging, so each stages
  // at its gather (addPrefillLayer), and the last step's stage reads the
  // next command's rows ahead.
  const uint32_t ple = weights_.layout.pleLayer;
  if (!chunks.front().decode && layers.first <= ple && ple < layers.end) {
    if (steps.size() == 1)
      steps_.addPrefillStage(graph, steps.front().scratch, steps.front().rows * geometry_.pleHeads(),
                              steps_.readAhead(chunks));
    else
      steps.back().readAhead = steps_.readAhead(chunks);
  }
  // A stage: the head's rows in before its layers, and the state after them out.
  const bool stage = lo_ > 0;
  if (stage) {
    const QwenTargetPrefillChunk &chunk = chunks.front();
    const uint32_t rows = chunk.rows;
    const Qwen4Scratch &h = steps.front().scratch;
    stageRowsIn(graph, h, rows, stageIn_.x, stageIn_.y, stageIn_.inj);
    const std::vector<metal::MetalBuffer> outputs = addPrefillLayers(std::span(steps), *this, layers);
    stageRowsOut(graph, h, rows, !chunk.decode, stageOut_.x, stageOut_.y, stageOut_.inj);
    // The draft's captures of this run's layers, which its head's draft reads:
    // each capture layer's rows of every span after the state, in capture
    // slot order (the head's wire carries the spans).
    if (!stageCaptureLayers_.empty() && !stageCaptureSpans_.empty()) {
      metal::MetalBuffer captured = steps.front().buffers.captured;
      if (chunk.decode) {
        // A decode step's captures are the rows of its one lane, in the
        // decode arena's captured hidden rows.
        captured = stageDecodeCaptured_;
      }
      // The captured rows are a row of every capture's hidden values: slot s
      // of row r at r * capturedHiddenSize + s * hiddenSize.
      const uint32_t width = geometry_.hiddenSize, rowWidth = geometry_.capturedHiddenSize();
      // The slots of the layers this Mac runs: its geometry numbers a capture
      // slot for every layer of the trunk, those before its run too.
      const std::vector<uint32_t> slots = stageCaptureSlots_;
      const std::vector<split::CaptureSpan> spans = stageCaptureSpans_;
      // Nothing to copy where the pass holds no captured rows (its chunk captures
      // none: the arena's view is empty).
      if (!captured.contents() || !stageOut_.captures) return outputs;
      graph.host([captured, out = stageOut_.captures, width, rowWidth, slots, spans] {
        const auto *source = static_cast<const uint8_t *>(captured.contents());
        auto *destination = static_cast<uint8_t *>(out);
        uint32_t outRow = 0;
        for (size_t at = 0; at < slots.size(); ++at)
          for (const split::CaptureSpan &span : spans)
            for (uint32_t row = 0; row < span.rows; ++row) {
              std::memcpy(destination + uint64_t(outRow++) * width * sizeof(uint16_t),
                          source + (uint64_t(span.dest + row) * rowWidth + uint64_t(slots[at]) * width) *
                                       sizeof(uint16_t),
                          uint64_t(width) * sizeof(uint16_t));
            }
      });
    }
    return outputs;
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

ops::PreparedInput Qwen4ExpTarget::addMix(PrefillStep &step, const Qwen4HyperWeights &hyper,
                                          metal::MetalBuffer output, bool combines,
                                          ops::LinearInput next) const {
  const Qwen4Scratch &h = step.scratch;
  const ops::LinearScratch scratch = step.buffers.linearScratch;
  const ops::Linear &linear = this->linear(step);
  const ops::HyperShape hs = hyperShape(geometry_);
  ops::HyperConnection::addNorm(step.graph, h.streams, hyper.norm, hyper.inject, h.normalized, h.weights, hs,
                                step.rows, combines ? h.branch : metal::MetalBuffer{},
                                {h.normPartials, h.normCounters}, operators_.hyperNormGroupRows(step.rows));
  // The down projection's plan runs the low step as its epilogue where its
  // tile takes it and the up projection reads the low rows plain: the low
  // step of its own took 1.0 us a mix at 16 rows on a 16-core M5 Pro, its
  // dispatch. Else it runs apart, into the up projection's table where that
  // reads one.
  const ops::LinearPlan downPlan = linear.plan(hyper.down, step.rows), upPlan = linear.plan(hyper.up, step.rows);
  const bool lowInDown =
      upPlan.input() == ops::LinearInput::Plain && ops::Linear::takesHyperLow(downPlan, hyper.down);
  linear.add(step.graph, {.input = h.normalized, .output = h.low, .scratch = scratch}, hyper.down,
             lowInDown ? linear.plan(hyper.down, step.rows, ops::LinearEpilogue::HyperLow) : downPlan);
  ops::PreparedInput prepared =
      lowInDown ? ops::PreparedInput{}
                : ops::HyperConnection::addLow(step.graph, h.low, hs, step.rows, scratch, upPlan.input());
  const std::optional<ops::LinearPlan> mixPlan =
      next == ops::LinearInput::Plain ? linear.hyperMixPlan(hyper.up, step.rows) : std::nullopt;
  if (mixPlan) {
    linear.add(step.graph,
               {.input = h.low, .output = std::move(output), .residual = h.normalized, .scratch = scratch,
                .prepared = std::move(prepared)},
               hyper.up, *mixPlan);
    return {};
  }
  linear.add(step.graph, {.input = h.low, .output = h.gate, .scratch = scratch, .prepared = std::move(prepared)},
             hyper.up, upPlan);
  return ops::HyperConnection::addMix(step.graph, h.normalized, h.gate, std::move(output), hs, step.rows, scratch,
                                      next);
}

void Qwen4ExpTarget::addPrefillBegin(PrefillStep &step) const {
  // A group's Normalized and Hidden1 lie over its Hidden0 (targetArenaLayout,
  // RuntimeArenas.hpp): the streams take these rows before the first mix
  // writes Normalized over them.
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams, hyperShape(geometry_),
                                step.rows);
}

bool Qwen4ExpTarget::attends(uint32_t index) const {
  return index >= lo_ && std::holds_alternative<QwenAttentionWeights>(applications_[index]->mixer);
}

bool Qwen4ExpTarget::defersCombine(const PrefillStep &step, uint32_t index) const {
  if (!step.decode && (!step.singleStep || index < step.rangeFirst ||
                       (index + 1 >= step.rangeEnd && step.rangeEnd != applications_.size())))
    return false;
  // A head hands its rows off after this layer: they are complete before the
  // hop, so the combine runs here (Remote::pass reads them). A layer with no
  // next layer held here (a head's last, a stage's last) combines here too:
  // no later layer's mix combines its branch.
  const bool next = index + 1 < hi_;
  const bool readsStreams = next && (applications_[index + 1]->ple || loops(index + 1));
  return next && step.decode && !readsStreams &&
         (geometry_.draftReadsNextMix || !geometry_.captureSlot(index));
}

void Qwen4ExpTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const uint32_t rows = step.rows;
  const auto f32Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<float>(buffer, begin, count, width);
  };
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<uint16_t>(buffer, begin, count, width);
  };
  const Qwen4ExpLayerWeights &layer = *applications_[index];
  // A prompt chunk's normalized, gate, PLE convolution and gated rows lie
  // over its QSA scores (Qwen4Steps::prefillScratch). That holds for the
  // order here: the loop's steps, the PLE through its captures' histories,
  // the mixer's mix, the QSA's scores and the FFN's mix, each done with its
  // rows before the next writes them.
  addLoop(step, index);
  if (layer.ple) {
    const Qwen4PleWeights &ple = *layer.ple;
    const ops::NgramShape ps = ngramShape(geometry_);
    const ops::Linear &linear = this->linear(step);
    // A decode step staged its rows beside its input (addVerifyInput), and
    // a command's one chunk before its layers (addPrefill).
    if (!step.decode && !step.singleStep)
      steps_.addPrefillStage(step.graph, h, rows * geometry_.pleHeads(), std::move(step.readAhead));
    addPleGather(step.graph, h, rows * geometry_.pleHeads());
    linear.addProjection(step.graph, h.pleRows, ple.key, h.gate, rows, b.linearScratch);
    linear.addProjection(step.graph, h.pleRows, ple.value, h.pleValue, rows, b.linearScratch);
    ops::NgramEmbedding::addGate(step.graph, h.gate, h.pleValue, h.streams, ple.keyNorm, ple.queryNorm,
                                 ple.convolutionNorm, h.pleGated, h.pleConvolution, ps, rows);
    // Every sequence's rows after its history, the start of its auxiliary
    // state, in one dispatch, by the step's layout: a prompt sequence's in
    // order, writing its history after them (and a state captured inside the
    // command the history after its row), a decode lane's each along its
    // path of the lane's tree, whose commit writes the history after the path
    // it accepts.
    const metal::MetalBuffer tree = step.decode ? step.decode->tree : metal::MetalBuffer{};
    ops::NgramEmbedding::addConvolution(step.graph, u16Rows(h.pleConvolution, 0, rows, ps.width()), step.auxiliary,
                                        ple.convolution, f32Rows(h.pleGated, 0, rows, ps.width()),
                                        f32Rows(h.streams, 0, rows, ps.width()), ps, b.laneRows, step.layoutRows(),
                                        tree);
    // A stage's rows arrive with their history, and it captures no state at
    // the pass's end: its history out is its scratch.
    if (!lo_)
      for (const QwenTargetPrefillSequence &sequence : step.sequences)
        for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
          addCaptureHistory(step.graph, h, sequence.rowBegin, sequence.auxiliaryIn, capture);
  }
  std::visit(
      [&](const auto &mixer) {
        // The mix before this layer's is a held layer's: the layer before index
        // is index - 1, unless the stage's run begins here.
        const bool before = index > lo_ && defersCombine(step, index - 1);
        const ops::PreparedInput input = addMix(step, layer.mixerHyper, b.normalized, before,
                                                linear(step).plan(mixer.inputProjection, step.rows).input());
        // A family whose drafts read the next layer's mix (draftReadsNextMix)
        // captures the previous layer's id from the rows this mix wrote,
        // which its plain and table layouts both write.
        // A stage's run begins at its own first layer, whose capture is the row
        // before it (the head's last layer's): it writes it too, from the rows
        // it was sent.
        if (geometry_.draftReadsNextMix && (index > lo_ || lo_ > 0)) addDraftCapture(step, index - 1, b.normalized);
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>)
          addPrefillMixer(step, mixer, input, {h.branch, {}});
        else
          addPrefillMixer(step, mixer, input, {h.branch, {}},
                          step.decode ? addDecodeQsa(step, *layer.indexer) : addPrefillQsa(step, *layer.indexer));
      },
      layer.mixer);
  addMix(step, layer.ffnHyper, b.normalized, true);
  // After the last mixer's state writes only the sequence ends feed the
  // head. A layer captured for the draft still needs every row.
  const bool lastOnly = !step.decode && index + 1 == geometry_.layers && step.sequences.size() == 1 &&
                        !geometry_.captureSlot(index) && !layer.ffn.sharedLora && !layer.ffn.stream;
  ops::MoE::addRouting(step.graph, step.ffn, layer.ffn, *step.moe, lastOnly);
}

bool Qwen4ExpTarget::loops(uint32_t index) const {
  index -= lo_;
  if (!weights_.loop) return false;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index);
  const auto &mixers = weights_.loop->mixers;
  return loop.isLoopLayer(layer) &&
         (layer == loop.first ||
          (loop.pass(index) && std::ranges::find(mixers, layer, &Qwen4LoopMixer::layer) != mixers.end()));
}

void Qwen4ExpTarget::addLoop(PrefillStep &step, uint32_t application) const {
  if (!loops(application)) return;
  const uint32_t index = application - lo_;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index), pass = loop.pass(index), rows = step.rows;
  const Qwen4Scratch &h = step.scratch;
  const Qwen4LoopWeights &adapter = *weights_.loop;
  const ops::HyperShape hs = hyperShape(geometry_);
  const uint32_t width = geometry_.streamWidth();
  // The fp32 streams copied bit for bit, two bf16 words a value.
  if (pass == 0) {
    if (layer == loop.first)
      ops::RowCopy::add(step.graph, h.streams, {0, 2 * width, 0}, h.loopAnchor, {0, 2 * width, 0}, rows, 2 * width);
    return;
  }
  const Qwen4LoopPass &gates = adapter.passes[pass - 1];
  if (layer == loop.first) {
    // The entry's projection input: the exit's norm, then the anchor's.
    ops::HyperConnection::addNorm(step.graph, h.streams, adapter.exitNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, 0}, rows, width);
    ops::HyperConnection::addNorm(step.graph, h.loopAnchor, adapter.anchorNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, width}, rows, width);
    addLoopProjection(step, h.loopInput, adapter.entryDown, adapter.entryUp);
    ops::HyperConnection::addLoopEntry(step.graph,
                                       {h.streams, h.loopExit, h.loopAnchor, h.loopDelta, adapter.exitNorm,
                                        gates.entry.first, gates.entry.second},
                                       hs, rows);
  }
  const auto mixer = std::ranges::find(adapter.mixers, layer, &Qwen4LoopMixer::layer);
  if (mixer == adapter.mixers.end()) return;
  const Qwen4LoopGates &mixerGates = gates.mixers[static_cast<size_t>(mixer - adapter.mixers.begin())];
  ops::HyperConnection::addNorm(step.graph, h.loopExit, mixer->norm, {}, h.normalized, {}, hs, rows);
  addLoopProjection(step, h.normalized, mixer->down, mixer->up);
  ops::HyperConnection::addLoopMixer(step.graph, h.streams, h.loopDelta, mixerGates.first, mixerGates.second, hs,
                                     rows);
}

void Qwen4ExpTarget::addLoopProjection(PrefillStep &step, metal::MetalBuffer input, const ops::Projection &down,
                                       const ops::Projection &up) const {
  const ops::Linear &linear = this->linear(step);
  const auto segment = [](const ops::Projection &projection) -> const ops::QuantizedSegment & {
    return projection.blocks().segments.front();
  };
  ops::addGgufFloat(step.graph, std::move(input), segment(down), step.scratch.low, step.rows, down.outputSize, 0,
                    ops::FloatOutput::BFloat16, linear.floatPlan(step.rows, segment(down)));
  ops::addGgufFloat(step.graph, step.scratch.low, segment(up), step.scratch.loopDelta, step.rows, up.outputSize, 0,
                    ops::FloatOutput::Float32, linear.floatPlan(step.rows, segment(up)));
}

const ops::BlockMoeWeights *Qwen4ExpTarget::moe(uint32_t index) const { return &applications_[index]->ffn; }

void Qwen4ExpTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const Qwen4Scratch &h = step.scratch;
  const auto &ffn = applications_[index]->ffn;
  ops::MoE::addExpertOutputs(step.graph, step.ffn, ffn, *step.moe);
  if (ffn.sharedLora) {
    // Use the ordinary dense projections for the adapted expert. Replace
    // its grouped rows before the router applies the scalar gate, once.
    linear(step).addSwiGlu(step.graph, {&ffn.sharedGateProjection, &ffn.sharedUpProjection, &ffn.sharedDownProjection},
                           {step.ffn.input, h.sharedGate, h.sharedInter, step.buffers.linearScratch},
                           h.zeros, h.branch, step.rows);
    ops::lora::replaceSharedOutput(step.graph, step.ffn, *step.moe);
  }
  ops::MoE::addCombine(step.graph, step.ffn, *step.moe);
  // A layer whose combine the next layer's mix norm takes (defersCombine) does
  // not combine here: the next layer's addMix does it with this layer's branch
  // and injection weights. A layer with no next held layer, or one whose next
  // layer reads the streams before its norm, combines here.
  if (!defersCombine(step, index))
    ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hyperShape(geometry_), step.rows);
  // The head's last layer: the rows go to the Macs that run the rest, and
  // come back after their layers; then its own final mix, which the runtime
  // reads instead of addPrefillEnd's. The GPU signals the event once this
  // command's work is done; the hop runs on the CPU while the GPU waits,
  // never inside a GPU wait a slow network could time out.
  if (remote_ && index + 1 == hi_) {
    addHop(step);
    // The final mix of the rows the hop brought back, into the streams, of
    // which the hidden rows are the head's final hidden (addPrefillEnd's
    // mix, which the runtime skips for a split).
    splitFinalHidden_ = step.scratch.streams;
    addMix(step, weights_.finalHyper, splitFinalHidden_, false);
  }
  // The draft reads a decode step's every row of the layers it captures: the
  // mean of their streams, unless it reads the next layer's mix
  // (addPrefillLayer).
  if (geometry_.draftReadsNextMix) return;
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(index))
      addStreamCapture(step.graph, geometry_, *slot, h.streams, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
    addStreamCapture(step.graph, geometry_, slot, rowsOf<float>(h.streams, source, rows, geometry_.streamWidth()),
                     step.buffers.captured, destination, rows);
  });
}

// The head's hop: the command signals an event once its work is done, the
// host step waits for that on the CPU, sends the rows' state to the stages
// and writes theirs back into the same buffers.
void Qwen4ExpTarget::addHop(PrefillStep &step) const {
  const std::shared_ptr<Remote> remote = remote_;
  void *x = step.scratch.streams.contents();
  void *y = step.scratch.branch.contents();
  void *inj = step.scratch.weights.contents();
  const int rows = static_cast<int>(step.rows);
  const size_t xb = step.rows * geometry_.streamWidth() * sizeof(float);
  const size_t yb = step.rows * geometry_.hiddenSize * sizeof(uint16_t);
  const size_t ib = step.rows * geometry_.hyperConnections * sizeof(float);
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
  // Each sequence's pages as the pass reads them, and the states it reaches.
  struct Sequence final {
    int seq;
    bool checked;
    std::vector<uint32_t> pages;
    std::vector<QwenTargetStageSave> saves;
  };
  auto held = std::make_shared<std::vector<Sequence>>();
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    held->push_back({int(sequence.stage), sequence.stageChecked,
                     {sequence.stagePages.begin(), sequence.stagePages.end()}, sequence.stageSaves});
  const auto exchange = [remote, held, kind, seq, pos, rows, n_pend, lane_cap, lanes, lane_seqs, lane_positions, tree,
                         laneRows, tree_bytes, layout_bytes, x, y, inj, xb, yb, ib, capture_layers, capture_slots,
                         capture_spans, captures, capture_row, captures_row_width, quiet] {
    for (const Sequence &sequence : *held) {
      remote->table(sequence.seq, sequence.pages, sequence.checked);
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

// A decode step's head reads every row of the final mix, which writes them
// as the head reads them (ops::Linear::headInput).
metal::MetalBuffer Qwen4ExpTarget::addPrefillEnd(PrefillStep &step) const {
  // A stage holds the model's last layers but not its mix and head, which the
  // head runs after its rows come back (addHop): its pass ends with its rows out.
  if (lo_ > 0) return {};
  // A split head's final mix ran after the hop (addPrefillExperts) into its
  // final hidden: a decode step's head reads those rows, a prompt's returns them.
  if (remote_) {
    if (step.decode)
      addHead(step.graph, linear(step), splitFinalHidden_, step.decode->logits, step.rows,
              step.buffers.linearScratch, {});
    return splitFinalHidden_;
  }
  const bool combines = defersCombine(step, geometry_.layers - 1);
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const ops::Linear &linear = this->linear(step);
    addHead(step.graph, linear, d->finalHidden, d->logits, step.rows, step.buffers.linearScratch,
            addMix(step, weights_.finalHyper, d->finalHidden, combines,
                   linear.headInput(vocabularyProjection(), step.rows)));
    return d->finalHidden;
  }
  // A group's Hidden1 lies over its Normalized (targetArenaLayout,
  // RuntimeArenas.hpp), which the last layer's experts read before this mix
  // writes Hidden1.
  addMix(step, weights_.finalHyper, step.buffers.hidden[1], combines);
  return step.buffers.hidden[1];
}

// The indexer projects every sequence's rows in one dispatch, by the chunk's
// layout; then each sequence's QSA is a dispatch of one: it pools the blocks
// its rows complete and keeps the keys of the block they leave open, and
// those of any state captured inside them; a sequence whose rows attend
// sparsely then selects their blocks, its lists after those of the sequences
// before it.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addPrefillQsa(PrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  // The layer's index among the attention layers this Mac holds.
  const uint32_t held = geometry_.heldAttention(layer);
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                           uint32_t width) {
    return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
  };
  // A sequence's rows are the whole of the views of them each dispatch takes.
  const auto qsaRows = [&](const QwenTargetPrefillSequence &sequence) {
    return ops::IndexerSequence{sequence.rows,
                                static_cast<uint32_t>(sequence.chunk.committed_tokens),
                                sequence.indexTable,
                                step.indexOffsets[held],
                                topBlocks,
                                h.maskWords,
                                h.scoreStride,
                                operators_.attentionTile()};
  };
  bool sparse = false;
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    sparse =
        sparse || ops::BlockIndexer::sparse(static_cast<uint32_t>(sequence.chunk.committed_tokens), sequence.rows, topBlocks);
  const metal::MetalBuffer allKeys = rowsOf<uint16_t>(h.qsaKeys, 0, step.rows, keyWidth);
  if (sparse) {
    addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows,
                          b.linearScratch);
    ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                  rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                  rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                  rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs),
                                  rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth), allKeys, b.laneRows,
                                  step.layoutRows());
  } else if (!addIndexerKeyProjection(step.graph, linear, b.normalized, indexer, h.indexerKey, allKeys, step.rows,
                                      b.linearScratch)) {
    ops::BlockIndexer::addProjectKeys(step.graph, rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), allKeys,
                                      b.laneRows, step.layoutRows());
  }
  std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
  std::vector<ops::BlockListRows> sparseRows;
  uint32_t lists = 0;
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const metal::MetalBuffer keys = u16Rows(h.qsaKeys, sequence, keyWidth);
    // The stage's auxiliary state begins at its first attention layer.
    const uint32_t pendingLayer = held;
    const metal::MetalBuffer pending = steps_.qsaPending(sequence.auxiliaryIn, pendingLayer);
    const ops::IndexerSequence rows = qsaRows(sequence);
    ops::BlockIndexer::addPool(step.graph, {step.blocks[index].records, step.blocks[index].count, keys, pending},
                               indexer.keyNorm, b.ropeInverseFrequencies, geometry_.ropeScaling.attentionFactor(),
                               rows, operators_.calibration().simdgroupMma);
    ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(sequence.auxiliaryOut, pendingLayer),
                                  rows.firstPosition, sequence.rows);
    for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
      ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(capture.auxiliary, pendingLayer),
                                    rows.firstPosition, capture.row);
    if (!ops::BlockIndexer::sparse(rows.firstPosition, sequence.rows, topBlocks)) continue;
    ops::BlockIndexer::addSelect(step.graph, u16Rows(h.qsaQueries, sequence, queryWidth), h.qsaScores, h.scoreRows,
                                 rowsOf<uint32_t>(h.qsaMask, sequence.rowBegin, sequence.rows, h.maskWords), rows);
    blocks[index] = {h.qsaLists, h.qsaListCounts, h.listStride, lists};
    sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, rows.firstPosition, lists});
    lists += step.attention->sequences()[index].lists();
  }
  if (!sparseRows.empty())
    ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, sparseRows, {b.laneRows, step.rows},
                                       {h.qsaLists, h.qsaListCounts, h.listStride, 0});
  return blocks;
}

void Qwen4ExpTarget::addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                                       metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const {
  const ops::NgramShape ps = ngramShape(geometry_);
  ops::NgramEmbedding::addHistory(graph, rowsOf<uint16_t>(scratch.pleConvolution, rowBegin, capture.row, ps.width()),
                                  std::move(auxiliaryIn), capture.auxiliary, ps, capture.row);
}

void Qwen4ExpTarget::addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                      metal::MetalBuffer captured) const {
  addCaptureHistory(graph, steps_.prefillScratch(0), 0, std::move(auxiliaryIn), {.row = 1, .auxiliary = captured});
}

void Qwen4ExpTarget::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request,
                                       std::span<const uint32_t> path) {
  steps_.prepareVerifyLane(lane, position, request, path);
}

void Qwen4ExpTarget::startVerifyReads() { steps_.startVerifyReads(); }

void Qwen4ExpTarget::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  steps_.addVerifyInput(graph, input);
}

// Every lane's QSA in one dispatch of each kernel, over its rows as the
// step lays them out on the device: a row that completes a block keeps the
// block, pooled from its path, as its block key, and a lane's rows select
// from the blocks complete before its anchor and their paths' block keys.
// Once a lane's rows attend sparsely, every lane's attends through its
// list: a lane's rows that keep every block select them all.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addDecodeQsa(PrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers &d = *step.decode;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  // The layer's index among the attention layers this Mac holds.
  const uint32_t held = geometry_.heldAttention(layer);
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const uint32_t lanes = d.step.lanes, laneCap = d.step.laneCap;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
  bool sparse = false;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    firstPositions[lane] = step.chunks[lane].committed_tokens;
    sparse = sparse || ops::BlockIndexer::sparse(firstPositions[lane], laneCap, topBlocks);
  }
  const ops::IndexerTreeRows tree{b.laneRows,
                                  d.tree,
                                  step.rows,
                                  laneCap,
                                  std::span(firstPositions).first(lanes),
                                  {step.indexTables, step.indexOffsets[held]},
                                  topBlocks,
                                  h.maskWords,
                                  h.scoreStride,
                                  operators_.attentionTile()};
  const metal::MetalBuffer queries = rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth);
  // The layer's keys and block keys, which the commit reads after the last
  // layer, and each lane's pending keys before the step, in its auxiliary
  // state.
  const metal::MetalBuffer keys = rowsOf<uint16_t>(h.qsaKeys, held * h.keyLayerRows, step.rows, keyWidth);
  const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(h.qsaBlockKeys, held * h.keyLayerRows, step.rows, keyWidth);
  const ops::IndexerBlocks pooled{step.laneBlocks.records, std::span(step.laneBlocks.counts).first(lanes),
                                   step.laneBlocks.laneRecords, keys, step.auxiliary, steps_.qsaPendingOffset(held)};
  if (!sparse) {
    if (!addIndexerKeyProjection(step.graph, linear, b.normalized, indexer, h.indexerKey, keys, step.rows,
                                 b.linearScratch))
      ops::BlockIndexer::addProjectKeys(step.graph, rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), keys,
                                        b.laneRows, {lanes, step.rows, laneCap});
    ops::BlockIndexer::addTreePool(step.graph, pooled, blockKeys, indexer.keyNorm, b.ropeInverseFrequencies,
                                   geometry_.ropeScaling.attentionFactor(), tree, operators_.calibration().simdgroupMma);
    return std::vector<ops::AttentionBlocks>(lanes, {h.qsaLists, h.qsaListCounts, 0, 0});
  }
  addIndexerProjections(step.graph, linear, b.normalized, indexer, h.indexerQuery, h.indexerKey, step.rows,
                        b.linearScratch);
  ops::BlockIndexer::addTreeProjectPool(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                        rowsOf<float>(h.indexerKey, 0, step.rows, keyWidth), indexer.queryNorm,
                                        rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                        rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs), queries, pooled,
                                        blockKeys, indexer.keyNorm, b.ropeInverseFrequencies,
                                        geometry_.ropeScaling.attentionFactor(), tree,
                                        operators_.calibration().simdgroupMma);
  const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(h.qsaRowMasks, 0, step.rows, 1);
  const ops::AttentionBlocks lists{h.qsaLists, h.qsaListCounts, h.listStride, 0, {}, {}, rowMasks};
  ops::BlockIndexer::addTreeSelect(step.graph, queries, blockKeys, h.qsaScores,
                                   rowsOf<uint32_t>(h.qsaMask, 0, step.rows, h.maskWords), rowMasks, tree,
                                   h.qsaSelectScratch);
  // A lane's tiles at the lane cap take their lists after the lanes before
  // it, as a prompt chunk's sequences' do, a tile past its rows an empty one.
  std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
  std::vector<ops::AttentionBlocks> blocks(lanes, lists);
  for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
    laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
    blocks[lane].list = list;
    list += step.attention->sequences()[lane].lists();
  }
  ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, std::span(laneLists).first(lanes),
                                     {b.laneRows, step.rows}, lists);
  return blocks;
}

void Qwen4ExpTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                  metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
}

void Qwen4ExpTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                    const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const uint32_t lanes = step.lanes;
  // Every lane's PLE history after its accepted path in one dispatch, from
  // the convolution inputs its verify wrote of its rows, by the step's
  // layout. A stage holding none of the PLE block keeps no history: its
  // auxiliary state begins with its layers' pending keys, which a history
  // write would overwrite.
  const ops::NgramShape shape = ngramShape(geometry_);
  const ops::LayoutRows rows{lanes, step.rows, step.laneCap};
  const Qwen4Scratch scratch = steps_.verifyScratch(rows.rows);
  if (geometry_.heldPleHistoryBytes())
    ops::NgramEmbedding::addCommit(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, rows.rows, shape.width()),
                                   buffers.auxiliaryIn, buffers.auxiliaryOut, buffers.retainedRows, shape,
                                   buffers.laneRows, rows);
  // Each lane's blocks its accepted path completes into the index, and its
  // QSA pending keys after the path.
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  const auto positions = steps_.verifyPositions(lanes);
  ops::BlockIndexer::addCommit(graph, {scratch.qsaKeys, scratch.qsaBlockKeys, layers, scratch.keyLayerRows,
                                       buffers.retainedRows, buffers.laneRows, std::span(positions).first(lanes),
                                       buffers.auxiliaryIn, buffers.auxiliaryOut, steps_.qsaPendingOffset(0),
                                       buffers.indexTables, buffers.indexLayerBytes});
}

void Qwen4ExpTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                  const ops::StepRows &step) const {
  QwenTarget::addStateFold(graph, buffers, rows, step);
  // The lane's PLE history and pending keys of every attention layer after
  // its path's first `rows` rows, from the convolution inputs and raw keys
  // its verify wrote of its block, as addStateCommit's dispatches write them
  // where the lane retained exactly those rows.
  const ops::NgramShape shape = ngramShape(geometry_);
  const Qwen4Scratch scratch = steps_.verifyScratch(step.rows);
  // As addStateCommit: a stage keeps no PLE history.
  if (geometry_.heldPleHistoryBytes())
    ops::NgramEmbedding::addFold(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, step.rows, shape.width()),
                                 buffers.auxiliaryIn, buffers.foldAuxiliary, buffers.retainedRows, shape,
                                 buffers.laneRows, step.rows, rows);
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  const std::array<uint32_t, 1> anchor{buffers.position};
  ops::BlockIndexer::addFold(graph,
                             {.keys = scratch.qsaKeys,
                              .blockKeys = scratch.qsaBlockKeys,
                              .layers = layers,
                              .layerRows = scratch.keyLayerRows,
                              .paths = buffers.retainedRows,
                              .laneRows = buffers.laneRows,
                              .anchors = anchor,
                              .statesIn = std::span(&buffers.auxiliaryIn, 1),
                              .statesOut = std::span(&buffers.foldAuxiliary, 1),
                              .pendingOffset = steps_.qsaPendingOffset(0)},
                             rows);
}

void Qwen4ExpTarget::addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const {
  if (!weights_.streamedTable) {
    ops::Embedding::add(graph, scratch.pleIndices, weights_.pleTable, scratch.pleRows, count);
    return;
  }
  // A decode step's stage (Qwen4Steps::addVerifyInput) or a prompt chunk's
  // (addPrefillStage), whose beside dispatches end here: the gather reads
  // the rows it staged.
  graph.joinHost();
  // At most `count` distinct rows, each slot below it: the gather of the
  // table's rows with the staging as a table of `count` rows, so a row's
  // values are computed exactly as from the table.
  const ops::EmbeddingWeights staged{count, geometry_.pleHeadDimension,
                                     ops::StoredRows(scratch.pleStaging, weights_.pleFormat)};
  ops::Embedding::add(graph, scratch.pleSlots, staged, scratch.pleRows, count);
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights) {
  const auto hyper = [&](const Qwen4HyperWeights &mix) {
    geometry.include(mix.down);
    geometry.include(mix.up);
  };
  for (const Qwen4ExpLayerWeights &layer : weights.layers) {
    hyper(layer.mixerHyper);
    hyper(layer.ffnHyper);
    if (layer.indexer) {
      geometry.include(layer.indexer->query);
      geometry.include(layer.indexer->key);
    }
    if (layer.ple) {
      geometry.include(layer.ple->key);
      geometry.include(layer.ple->value);
    }
    // A runtime LoRA adapter's external shared FFN runs these projections
    // beside the MoE passes (addPrefillExperts); register them like the
    // hyper mixes so their plans calibrate.
    if (layer.ffn.sharedLora) {
      geometry.sharedExpertLora = true;
      geometry.include(layer.ffn.sharedGateProjection);
      geometry.include(layer.ffn.sharedUpProjection);
      geometry.include(layer.ffn.sharedDownProjection);
    }
  }
  // A stage past the head loads no final mix: it includes nothing.
  if (weights.finalHyper.down.outputSize) hyper(weights.finalHyper);
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<Qwen4ExpTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes, bool) {
  return Qwen4Steps::scratchBytes(geometry, tableRowBytes, prefillChunks, layout.looped());
}

// A stage takes a prefill chunk's table rows, pleHeads() for each of its
// rows (Qwen4Steps::addPrefillStage), and the read-ahead of the next prefill
// command, a group's chunks at most (Qwen4Steps::readAhead), may have them
// queued or in flight beside a chunk's more.
SparseRowStoreOptions streamedTableRows(const Qwen4ExpLayout &layout) {
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * layout.pleHeads();
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

} // namespace splash::model
