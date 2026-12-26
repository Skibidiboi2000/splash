#include "model/MuseGlimmer.hpp"

#include "model/QwenTargetLoader.hpp"

#include <algorithm>

namespace splash::model {

// Reads each layer image in the order its GGUF plan lays it out (MuseGlimmerGguf.cpp).
MuseGlimmerWeights loadTargetWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                     const QwenTargetFiles &files) {
  return loadQwenTarget<MuseGlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        const uint32_t hidden = layout.hiddenSize;
        MuseGlimmerWeights result;
        result.layout = layout;
        // A Mac of a split loads the layers it holds, whose images the loader
        // begins with, and the head's images where it runs the head.
        const uint32_t held = layout.heldLayers();
        result.layers.reserve(held);
        for (uint32_t index = 0; index < held; ++index) {
          WeightFile file = loader.layer(index);
          MuseGlimmerLayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, hidden, "input-norm");
          layer.mixer = readQwenAttention(file, format, layout);
          // In bf16 the matrix and prefill tiles reduce K in different orders, which INT8 KV magnifies when a lane
          // joins a wider decode. The int8 tiles, whose products are exact, differ in fewer values and follow the rows.
          auto &qkv = layer.mixer.inputProjection;
          qkv.keepDecodeMatrix = std::ranges::any_of(qkv.blocks().segments, [](const auto &segment) {
            return segment.formatId == GGUF_FMT_Q4K;
          });
          layer.attentionPostNorm = format.norm(file, hidden, "attention-post-norm", layout.postNormEpsilon);
          layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
          layer.ffn = readDenseFfn(file, format, layout);
          layer.ffnPostNorm = format.norm(file, hidden, "ffn-post-norm", layout.postNormEpsilon);
          result.files.push_back(file.finish());
        }
        // A GGUF's plan lays the parts of shared FFNs after the layers held
        // (MuseGlimmerGguf.cpp); a safetensors checkpoint's shares none.
        const bool shares = layout.sharedChannels && std::holds_alternative<std::reference_wrapper<GgufTargetLoader>>(files);
        for (uint32_t index = 0; shares && index < layout.layers; ++index) {
          WeightFile file = loader.layer(held + index);
          MuseGlimmerFfnPart &part = result.parts.emplace_back();
          const uint32_t channels = layout.channels(index).count;
          if (layout.holds(index)) {
            const MuseGlimmerLayerWeights &layer = result.layers[index - layout.heldLo()];
            part.gate = layer.ffn.gate.rows(backend, {{0, channels}});
            part.up = layer.ffn.up.rows(backend, {{0, channels}});
          } else {
            part.gate = format.projection(file, channels, hidden, "mlp-gate-part");
            part.up = format.projection(file, channels, hidden, "mlp-up-part");
          }
          part.down = format.projection(file, hidden, channels, "mlp-down-part");
          result.files.push_back(file.finish());
        }
        if (shares) result.exchange = ops::ExchangeBuffers::create(backend, hidden * QwenTarget::kMostSharedRows);
        if (!layout.heldLo())
          readQwenTargetHead(result, layout, loader, format, [&](WeightFile &file) {
          result.tokenNorm = format.norm(file, hidden, "token-norm");
        });
        return result;
      });
}

} // namespace splash::model
