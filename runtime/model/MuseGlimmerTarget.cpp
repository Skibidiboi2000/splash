#include "model/MuseGlimmerTarget.hpp"

#include "ops/AneFfn.hpp"
#include "ops/Normalization.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::model {

MuseGlimmerTarget::MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  static_assert(MuseGlimmerLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(weights.layers.size(), weights.layers.size());
  requireSharedAttention();
  requireDraftRows(false, false);
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::addPrefill(metal::CommandGraph &graph,
                                                              std::span<const QwenTargetPrefillChunk> chunks,
                                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                              QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (PrefillStep &step : steps) {
    planAttention(step);
    // A command that begins past the first layer held here, which the Neural
    // Engine's split never runs, reads the input norm the command before it
    // left in the chunk's normalized rows (addPrefillLayer).
    if (layers.first != heldLo()) step.normalized = ops::PreparedInput{step.buffers.normalized, ops::LinearInput::Plain};
  }
  return addSplitLayers(std::span(steps), *this, layers);
}

void MuseGlimmerTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                     metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                     ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void MuseGlimmerTarget::addPrefillBegin(PrefillStep &step) const {
  const ops::NormRows rows{step.buffers.hidden[0], geometry_.residualElement()};
  ops::Normalization::addRms(step.graph, rows, weights_.tokenNorm, rows, geometry_.hiddenSize, step.rows);
}

// x += post(attention(norm(x))), then x += post(ffn(norm(x))), in place on the fp32 stream in buffers.hidden[0].
// Each post norm also writes the next sublayer's norm; the chunks of a group share scratch, so that norm is plain.
void MuseGlimmerTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const uint32_t held = index - heldLo();
  const MuseGlimmerLayerWeights &layer = weights_.layers[held];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer &stream = b.hidden[0];
  // Each sublayer's projected rows before its post norm.
  const metal::MetalBuffer &sublayerOutput = b.attentionOutput;
  planOutputRows(step, index);
  const ops::SwiGluProjections ffn = sharesFfn(step) ? sharedFfn(index) : layer.ffn.projections();

  std::optional<ops::PreparedInput> normalized = std::exchange(step.normalized, std::nullopt);
  if (!normalized)
    normalized = ops::Normalization::addRms(step.graph, {stream, geometry_.residualElement()}, layer.inputNorm,
                                            b.normalized, width, step.rows, b.linearScratch,
                                            linear.plan(layer.mixer.inputProjection, step.rows).input());
  addPrefillMixer(step, layer.mixer, *normalized, BlockOutput{sublayerOutput, {}});
  const metal::MetalBuffer output = addReadResidual(step, stream, b.hidden[1]);
  const ops::PreparedInput ffnInput = ops::Normalization::addRmsResidualRms(
      step.graph, sublayerOutput, layer.attentionPostNorm, output, layer.ffnNorm, b.normalized, width,
      step.outputRows(), b.linearScratch, denseFfnInput(step, ffn));
  ops::PostNorm ffnPostNorm{layer.ffnPostNorm, sublayerOutput};
  // The last layer of a split's run hands its stream on alone: the Mac that
  // reads it norms it.
  if (index + 1 < heldHi())
    ffnPostNorm.next = ops::NextNorm{
        weights_.layers[held + 1].inputNorm, b.normalized, b.linearScratch,
        step.decode ? linear.plan(weights_.layers[held + 1].mixer.inputProjection, step.rows).input()
                    : ops::LinearInput::Plain};
  else if (step.decode && !geometry_.splitRun())
    ffnPostNorm.next = ops::NextNorm{weights_.finalNorm, step.decode->finalHidden, b.linearScratch,
                                     linear.plan(vocabularyProjection(), step.rows).input()};
  step.normalized = addPrefillPostNormedFfn(step, index, ffn, ffnInput, output, ffnPostNorm);
}

void MuseGlimmerTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  addReadRows(step, b.hidden[1], b.hidden[0]);
  addDraftCapture(step, index, b.hidden[0]);
  if (remote_ && index + 1 == heldHi()) {
    addHop(step, splitStream(step));
    splitFinalHidden_ = b.hidden[0];
  }
}

// A decode step's last layer wrote its final norm with its FFN's post norm.
metal::MetalBuffer MuseGlimmerTarget::addPrefillEnd(PrefillStep &step) const {
  if (const QwenTargetDecodeBuffers *d = step.decode; d && remote_) {
    addNormalizedHead(step.graph, linear(step), weights_.finalNorm, step.buffers.hidden[0], d->finalHidden, d->logits,
                      step.rows, step.buffers.linearScratch);
  } else if (d) {
    const std::optional<ops::PreparedInput> finalNorm = std::exchange(step.normalized, std::nullopt);
    if (!finalNorm) throw std::logic_error("a Muse Glimmer decode step's last layer wrote no final norm");
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, *finalNorm,
            d->ranks);
  }
  return step.buffers.hidden[0];
}

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

} // namespace splash::model
