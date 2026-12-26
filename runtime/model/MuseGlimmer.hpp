#pragma once

// Muse Glimmer 1.5: layout, weights and target factory. Every layer attends, three of four over a sliding window with
// RoPE, the fourth over every key without it; each sublayer's output passes a post norm before the residual.

#include "GgufTarget.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/RowExchange.hpp"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace splash::model {

struct SafetensorsTargetPlan;

inline constexpr uint32_t kMuseGlimmerLayers = 52;
// A bit per layer: all but every fourth (3, 7, ..., 51).
inline constexpr uint64_t kMuseGlimmerSlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < kMuseGlimmerLayers; ++layer)
    if (layer % 4 != 3) layers |= uint64_t{1} << layer;
  return layers;
}();

struct MuseGlimmerLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "muse_glimmer_text";
  static constexpr std::string_view ggufArchitecture = "muse-glimmer";
  static constexpr ops::VisionTower visionTower = ops::VisionTower::MuseGlimmer;
  // Its RoPE has no axes of an image's grid.
  static constexpr bool sequentialImagePositions = true;
  static constexpr bool splitsAcrossMacs = true;
  // Of 19968: the other Mac's part travels there and back while this one runs its
  // own. Two M1 Pros ran a cycle of eight rows in 162 ms at 11776, 163 at 12544,
  // 166 at 11008 and 171 at 10240, and in 226 ms each its own layers whole.
  static constexpr uint32_t ownChannels = 11776;
  // The scale its queries take after their norm (a config's qk_scale_factor),
  // which is every weight of the q norm its GGUFs hold (attn_q_norm), beside
  // a k norm of 1s: no kernel takes it apart.
  static constexpr float queryScale = 3.87F;

  // A kernel compile-time constant (a config's post_norm_eps), never read from the file.
  double postNormEpsilon = SPLASH_RMS_EPSILON_E8;
  // The factor m of c tanh(m l / c) before the softcap; the head's image holds the final norm's weights times it.
  double logitMultiplier = 0.19611613513818404;

  // attentionNormMean is the mean of queryScale and 1, the weights its GGUFs' q and k norms hold.
  constexpr MuseGlimmerLayout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = kMuseGlimmerLayers,
                          .hiddenSize = 6656,
                          .vocabularySize = 202048,
                          .packedFullWidth = 8704,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGatesAfterQueries = true,
                          .float32NormsOnly = true,
                          .attentionNormMean = (queryScale + 1.0F) / 2.0F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 500'000.0F,
                          .slidingWindow = 2048,
                          .slidingLayers = kMuseGlimmerSlidingLayers,
                          .unrotatedLayers = ~kMuseGlimmerSlidingLayers & ((uint64_t{1} << kMuseGlimmerLayers) - 1),
                          .fullAttentionPeriod = 1,
                          .rmsEpsilon = SPLASH_RMS_EPSILON_E5,
                          .maskToken = 201818,
                          .stopTokens = {200001, 200008},
                          .logitSoftcap = 20.0F,
                          .draftSoftcap = false,
                          .ffnKind = QwenFfnKind::Dense,
                          .ffnEndsOnResidual = false,
                          .intermediateSize = 19968,
                          // Its publisher trained it with int8 inputs of its projections and unrounded queries.
                          .int8EveryStep = true,
                          .kvFormats = kv::kElementFormats | kv::formatBit(kv::Format::Q4)},
                         "Muse-Glimmer-1.5-30B"} {}
  bool operator==(const MuseGlimmerLayout &) const = default;
};

struct MuseGlimmerLayerWeights final {
  ops::NormWeights inputNorm;
  QwenAttentionWeights mixer;
  ops::NormWeights attentionPostNorm;
  ops::NormWeights ffnNorm;
  QwenDenseFfnWeights ffn;
  ops::NormWeights ffnPostNorm;
};

// The channels of a layer's FFN this Mac runs where a split's Macs share it
// (QwenHybridLayout::channels): the gate's and up's rows of them, and the
// down's inputs of them. Those of a layer it holds are views of the layer's
// gate and up beside a copy of the down's inputs, which the decode tiles read
// whole.
struct MuseGlimmerFfnPart final {
  ops::Projection gate, up, down;
  [[nodiscard]] ops::SwiGluProjections ffn() const noexcept { return {&gate, &up, &down}; }
};

// The target's weights: its layers, the weights of 1 of the norm its token
// rows pass, and the norm its head reads its last layer's rows through, its
// weights times the logits' multiplier.
struct MuseGlimmerWeights final : QwenTargetWeightsBase {
  MuseGlimmerLayout layout;
  std::vector<MuseGlimmerLayerWeights> layers;
  // A part a layer of the trunk, held here or not; none where the Macs of a
  // split do not share its FFNs.
  std::vector<MuseGlimmerFfnPart> parts;
  ops::ExchangeBuffers exchange;
  ops::NormWeights tokenNorm;
  ops::NormWeights finalNorm;
};

[[nodiscard]] MuseGlimmerWeights loadTargetWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                                   const QwenTargetFiles &files);

[[nodiscard]] GgufTargetPlan ggufTargetPlan(const MuseGlimmerLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout);

[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);

} // namespace splash::model
