#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "model/RopeScaling.hpp"
#include "model/StateLayout.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RelativeAttention.hpp"
#include "ops/StopTokens.hpp"
#include "ops/Vision.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace splash::model {

enum class QwenFfnKind : uint8_t { Dense, SparseMoe };

// The first 148,288 tokens (English, code, Chinese) and the last 320 (chat, tools, thinking).
inline constexpr ops::DraftVocabulary kQwenDraftVocabulary{148'288, 248'000};
// Without the CJK-only tokens, 95,724 to 148,274.
inline constexpr ops::DraftVocabulary kQwenNarrowDraftVocabulary{95'744, 248'000};

// The dimensions and tokens of a hybrid target: every fullAttentionPeriod-th layer attends, the
// others are GDN.
struct QwenTargetDimensions {
  // yarnContextTokens is zero for a family YaRN does not serve.
  uint32_t nativeContextTokens = 0;
  uint32_t yarnContextTokens = 0;
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t packedGdnWidth = 0;
  uint32_t packedFullWidth = 0;
  uint32_t convolutionDimension = 0;
  uint32_t gdnKeyHeads = 0;
  uint32_t gdnValueHeads = 0;
  uint32_t gdnHeadDimension = 0;
  // sigmoid(z) rather than silu(z).
  bool gdnSigmoidGate = false;
  uint32_t attentionWidth = 0;
  uint32_t attentionQueryHeads = 0;
  uint32_t attentionKvHeads = 0;
  uint32_t attentionHeadDimension = 0;
  // Whether the q projection also holds an output gate per query head, taken through a sigmoid.
  bool attentionGate = true;
  // [q | gate] over all heads rather than [q_h | gate_h] for each.
  bool attentionGatesAfterQueries = false;
  bool attentionSinks = false;
  // The norm kernels take F32 weights only, so images widen bf16 norms.
  bool float32NormsOnly = false;
  // The mean multiplier of the q and k norms, by which safetensors::normStorage tells how a
  // checkpoint stores its norms.
  float attentionNormMean = 0.0F;
  uint32_t rotaryPairs = 0;
  float rotaryTheta = 0.0F;
  // Masks with bit a for the a-th attention layer: sliding layers read the slidingWindow keys that
  // end at their row, its own included; unrotated ones take no RoPE.
  uint32_t slidingWindow = 0;
  uint64_t slidingLayers = 0;
  uint64_t unrotatedLayers = 0;
  uint32_t fullAttentionPeriod = 0;
  // x * rsqrt(mean(x^2) + epsilon) * w, compiled into the norm kernels.
  double rmsEpsilon = SPLASH_RMS_EPSILON;
  // The token of a draft's mask rows. A family without one gives a range its drafts choose from,
  // and maskToken is then the draft's.
  uint32_t maskToken = 0;
  uint32_t firstDraftMaskToken = 0;
  uint32_t lastDraftMaskToken = 0;
  ops::StopTokens stopTokens{};
  // The tokens drafts propose from while a lane's text stays in them; empty for the whole
  // vocabulary.
  ops::DraftVocabulary draftVocabulary{};
  // A narrower subset, tried first; empty for none.
  ops::DraftVocabulary narrowDraftVocabulary{};
  // c tanh(l / c), zero for none. Head rows past vocabularyTokens (zero for all) are padding
  // nothing selects.
  float logitSoftcap = 0.0F;
  uint32_t vocabularyTokens = 0;
  bool draftSoftcap = true;
  // What the drafts read at a target layer id: the layer's output rows, its input rows, or the mix
  // of its streams the next layer's mixer reads.
  bool draftReadsLayerInputs = false;
  bool draftEmbeddingNorm = false;
  bool draftReadsNextMix = false;
  QwenFfnKind ffnKind = QwenFfnKind::Dense;
  // Without a post norm. False holds the residual stream in fp32 (residualElement).
  bool ffnEndsOnResidual = true;
  uint32_t intermediateSize = 0;
  // The shared expert is sharedExpertSlices routed experts wide, zero for none. expertSelectionBias
  // ranks by score plus bias. Softcaps are c tanh(x / c), zero for none.
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  ops::MoeRouter moeRouter = ops::MoeRouter::Softmax;
  uint32_t sharedExpertSlices = 1;
  bool sharedExpertGate = true;
  bool expertSelectionBias = false;
  float expertRoutedScale = 1.0F;
  uint32_t expertGateSoftcap = 0;
  uint32_t expertUpSoftcap = 0;
  uint32_t leadingDenseLayers = 0;
  // The Qwen4 architecture's hyper-connections, QSA indexer and PLE n-gram embedding; zero for
  // none.
  uint32_t hyperConnections = 0;
  uint32_t hyperRank = 0;
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t indexerTopBlocks = 0;
  uint32_t indexerBlockTokens = 0;
  uint32_t pleLayer = 0;
  uint32_t pleNgram = 0;
  uint32_t pleHeadsPerNgram = 0;
  uint32_t pleHeadDimension = 0;
  uint32_t pleConvolutionTaps = 0;
  // Where a start gives no --activations, and whether `auto` stands for the recipe of Int8Activations::EveryStep.
  ops::Int8Activations activations = ops::Int8Activations::On;
  bool int8EveryStep = false;
  kv::Formats kvFormats = kv::kElementFormats;
  // LoRA modules are the Qwen layers' projections; a family of other layers takes no adapter.
  bool loraAdapters = true;

  [[nodiscard]] constexpr bool
  isFullAttentionLayer(uint32_t layer) const noexcept {
    return fullAttentionPeriod && (layer + 1) % fullAttentionPeriod == 0;
  }
  [[nodiscard]] constexpr uint32_t attentionLayersBefore(uint32_t layer) const noexcept {
    return fullAttentionPeriod ? layer / fullAttentionPeriod : 0;
  }
  // The trunk's layers [splitLo, splitHi) that a Mac of a split holds (heldBy),
  // whose KV and state its layouts are those of; every layer, splitHi zero, on
  // a Mac that runs alone.
  uint32_t splitLo = 0;
  uint32_t splitHi = 0;
  // On a Mac of a split whose two Macs run each layer's dense FFN together in a
  // decode step (model/ShareLink.hpp), the intermediate channels that the Mac
  // that holds the layer runs, the first of them, and the other Mac the rest;
  // 0 where each Mac runs its own layers whole.
  uint32_t sharedChannels = 0;
  // The channels of a layer's FFN this Mac runs: of one it holds, or of one the
  // other Mac does.
  struct Channels final {
    uint32_t first = 0, count = 0;
  };
  [[nodiscard]] constexpr uint32_t heldLo() const noexcept { return splitLo; }
  [[nodiscard]] constexpr uint32_t heldHi() const noexcept {
    return splitHi == 0 || splitHi > layers ? layers : splitHi;
  }
  [[nodiscard]] constexpr uint32_t heldLayers() const noexcept { return heldHi() - heldLo(); }
  [[nodiscard]] constexpr bool holds(uint32_t layer) const noexcept { return layer >= heldLo() && layer < heldHi(); }
  [[nodiscard]] constexpr Channels channels(uint32_t layer) const noexcept {
    return holds(layer) ? Channels{0, sharedChannels} : Channels{sharedChannels, intermediateSize - sharedChannels};
  }
  [[nodiscard]] constexpr uint32_t heldDenseLayers() const noexcept {
    return std::clamp(leadingDenseLayers, heldLo(), heldHi()) - heldLo();
  }
  [[nodiscard]] constexpr uint32_t heldAttentionLayers() const noexcept {
    if (heldLo() == 0 && heldHi() == layers) return attentionLayerCount();
    uint32_t count = 0;
    for (uint32_t layer = heldLo(); layer < heldHi(); ++layer) count += isFullAttentionLayer(layer) ? 1 : 0;
    return count;
  }
  [[nodiscard]] constexpr uint32_t heldGdnLayers() const noexcept { return heldLayers() - heldAttentionLayers(); }
  // The GDN and attention layers of the trunk before this Mac's run, and a
  // trunk layer counter's index among the layers this Mac holds.
  [[nodiscard]] constexpr uint32_t attentionLayersBeforeHeld() const noexcept {
    uint32_t count = 0;
    for (uint32_t layer = 0; layer < heldLo(); ++layer) count += isFullAttentionLayer(layer) ? 1 : 0;
    return count;
  }
  // The sliding layers this Mac holds, a bit per attention layer from its
  // first.
  [[nodiscard]] constexpr uint64_t heldSlidingLayers() const noexcept {
    if (!slidingLayers) return 0;
    const uint32_t before = attentionLayersBeforeHeld(), count = heldAttentionLayers();
    return slidingLayers >> before & (count < 64 ? (uint64_t{1} << count) - 1 : ~uint64_t{0});
  }
  [[nodiscard]] constexpr uint32_t gdnLayersBeforeHeld() const noexcept { return heldLo() - attentionLayersBeforeHeld(); }
  [[nodiscard]] constexpr uint32_t heldAttention(uint32_t trunkAttention) const noexcept {
    return trunkAttention - attentionLayersBeforeHeld();
  }
  [[nodiscard]] constexpr uint32_t heldGdn(uint32_t trunkGdn) const noexcept { return trunkGdn - gdnLayersBeforeHeld(); }
  [[nodiscard]] constexpr uint32_t attentionLayerCount() const noexcept { return attentionLayersBefore(layers); }
  [[nodiscard]] constexpr uint32_t gdnLayerCount() const noexcept { return layers - attentionLayerCount(); }
  [[nodiscard]] constexpr bool draftChoosesMaskToken() const noexcept { return lastDraftMaskToken != 0; }
  [[nodiscard]] constexpr uint32_t tokens() const noexcept {
    return vocabularyTokens ? vocabularyTokens : vocabularySize;
  }
  [[nodiscard]] constexpr ops::LogitFinishValues logitFinish() const noexcept { return {logitSoftcap, tokens()}; }
  [[nodiscard]] constexpr bool finishesLogits() const noexcept {
    return logitSoftcap != 0.0F || tokens() != vocabularySize;
  }
  [[nodiscard]] constexpr ops::LogitFinishValues draftLogitFinish() const noexcept {
    return {draftSoftcap ? logitSoftcap : 0.0F, tokens()};
  }
  // With draftReadsLayerInputs the head's rows too; with draftReadsNextMix not the last layer,
  // which no mixer follows.
  [[nodiscard]] constexpr uint32_t draftReadableLayers() const noexcept {
    return layers + (draftReadsLayerInputs ? 1u : 0u) - (draftReadsNextMix ? 1u : 0u);
  }
  [[nodiscard]] constexpr bool isMoeLayer(uint32_t layer) const noexcept {
    return ffnKind == QwenFfnKind::SparseMoe && layer >= leadingDenseLayers;
  }
  [[nodiscard]] constexpr uint32_t moeBlock(uint32_t layer) const noexcept { return layer - leadingDenseLayers; }
  // Without the formats of the expert weights.
  [[nodiscard]] constexpr ops::MoeShape moeBlockShape() const noexcept {
    return {.hiddenSize = hiddenSize,
            .experts = experts,
            .expertsPerToken = expertsPerToken,
            .expertIntermediateSize = expertIntermediateSize,
            .router = moeRouter,
            .sharedSlices = sharedExpertSlices,
            .sharedGate = sharedExpertGate,
            .selectionBias = expertSelectionBias,
            .routedScale = expertRoutedScale,
            .gateSoftcap = expertGateSoftcap,
            .upSoftcap = expertUpSoftcap};
  }
  // Rounded, so that a factor taken as a context over the native window serves that context.
  [[nodiscard]] uint32_t servedContextTokens(const RopeScaling &scaling) const noexcept {
    if (!scaling.yarn())
      return nativeContextTokens;
    return static_cast<uint32_t>(std::lround(nativeContextTokens * scaling.factor));
  }
  [[nodiscard]] constexpr uint32_t maximumContextTokens() const noexcept {
    return nativeContextTokens > yarnContextTokens ? nativeContextTokens : yarnContextTokens;
  }
  // fp32 where sublayers end in a post norm, whose sum rounds nowhere else.
  [[nodiscard]] constexpr ops::FloatOutput residualElement() const noexcept {
    return ffnEndsOnResidual ? ops::FloatOutput::BFloat16 : ops::FloatOutput::Float32;
  }
  [[nodiscard]] constexpr bool hyperConnected() const noexcept { return hyperConnections != 0; }
  [[nodiscard]] constexpr bool hasIndexer() const noexcept { return indexerHeads != 0; }
  [[nodiscard]] constexpr uint32_t streamWidth() const noexcept { return hyperConnections * hiddenSize; }
  [[nodiscard]] constexpr uint32_t pleHeads() const noexcept {
    return pleNgram ? (pleNgram - 1) * pleHeadsPerNgram : 0;
  }
  [[nodiscard]] constexpr uint32_t pleWidth() const noexcept { return pleHeads() * pleHeadDimension; }
  // In rows; the dilation is the n-gram size.
  [[nodiscard]] constexpr uint32_t pleHistory() const noexcept {
    return pleConvolutionTaps ? (pleConvolutionTaps - 1) * pleNgram : 0;
  }
  // bf16 rows of the streams.
  [[nodiscard]] constexpr uint64_t pleHistoryBytes() const noexcept {
    return uint64_t{pleHistory()} * streamWidth() * GdnStateLayout::bfloat16Bytes;
  }
  [[nodiscard]] constexpr uint32_t indexerTokens() const noexcept { return indexerTopBlocks * indexerBlockTokens; }
  // Per attention layer, the raw bf16 keys of the block a sequence has not completed, all but its
  // last token's.
  [[nodiscard]] constexpr uint64_t indexerPendingBytes() const noexcept {
    return indexerBlockTokens ? uint64_t{attentionLayerCount()} * (indexerBlockTokens - 1) * indexerHeadDimension *
                                    GdnStateLayout::bfloat16Bytes
                              : 0;
  }
  // The PLE history and the indexer's pending keys of the layers held here:
  // the PLE block's where it is held, the pending keys of the attention layers
  // held.
  [[nodiscard]] constexpr uint64_t heldPleHistoryBytes() const noexcept {
    const bool ple = pleLayer >= heldLo() && pleLayer < heldHi();
    return ple ? pleHistoryBytes() : 0;
  }
  [[nodiscard]] constexpr uint64_t heldIndexerPendingBytes() const noexcept {
    return indexerBlockTokens ? uint64_t{heldAttentionLayers()} * (indexerBlockTokens - 1) * indexerHeadDimension *
                                    GdnStateLayout::bfloat16Bytes
                              : 0;
  }
  bool operator==(const QwenTargetDimensions &) const = default;
};

// An architecture's layout type; each family is a value of it (model::kFamilies). flatConfig:
// config.json holds the text model's keys at its top level.
struct QwenHybridLayout : QwenTargetDimensions {
  static constexpr bool flatConfig = false;
  static constexpr std::array<std::string_view, 0> otherModelTypes{};
  static constexpr ops::VisionTower visionTower = ops::VisionTower::Qwen;
  // Whether image rows take their tokens' positions rather than M-RoPE's (t, h, w).
  static constexpr bool sequentialImagePositions = false;
  // Whether its target runs a run of its layers, the rest on another Mac
  // (heldBy, QwenTarget::splitRowBytes).
  static constexpr bool splitsAcrossMacs = false;
  // The channels the Mac that holds a layer runs of its dense FFN by default
  // where the split's Macs share it (sharedChannels), whole multiples of
  // kSharedChannelUnit, the inputs of the widest quantized block; 0 for a
  // family whose FFNs are not shared.
  static constexpr uint32_t ownChannels = 0;
  static constexpr uint32_t kSharedChannelUnit = 256;

  // As install/families.py names it.
  std::string_view family;

  [[nodiscard]] constexpr std::array<ops::RelativeAttentionVariant, 0> relativeAttention() const noexcept {
    return {};
  }
  [[nodiscard]] constexpr bool messageGates() const noexcept { return false; }

  // A sliding layer reads slidingWindow - 1 keys before its row's.
  [[nodiscard]] constexpr kv::Layout kvLayout() const noexcept {
    const kv::Reads reads = hasIndexer() ? kv::Reads::SelectedBlocks : kv::Reads::EveryPage;
    return {.attentionLayers = heldAttentionLayers(),
            .kvHeads = attentionKvHeads,
            .headDimension = attentionHeadDimension,
            .indexDimension = indexerHeadDimension,
            .valuesTokenMajor = kv::valuesTokenMajorFor(reads),
            .windowTokens = slidingWindow ? slidingWindow - 1 : 0,
            .windowedLayers = heldSlidingLayers(),
            .reads = reads};
  }
  // The auxiliary bytes hold the PLE history, then the indexer's pending keys.
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    return {.layers = heldGdnLayers(),
            .convolutionHistory = heldGdnLayers() ? kGdnConvolutionTaps - 1 : 0,
            .convolutionChannels = convolutionDimension,
            .recurrentGroups = gdnValueHeads,
            .recurrentRows = gdnHeadDimension,
            .recurrentColumns = gdnHeadDimension,
            .auxiliaryBytes = heldPleHistoryBytes() + heldIndexerPendingBytes()};
  }
  bool operator==(const QwenHybridLayout &) const = default;
};

} // namespace splash::model
