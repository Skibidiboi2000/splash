#include "model/MuseGlimmer.hpp"

#include "model/QwenTargetLoader.hpp"
#include "model/SparseRowStore.hpp"

#include <algorithm>

namespace splash::model {

// A layer image holds the layer's input norm, its attention
// (readQwenAttention: its gates follow every head's queries, in the q
// tensor's segment or one of their own, MuseGlimmerGguf.cpp) and the
// attention's post norm, the norm before its FFN, the FFN's gate, up and down
// and the FFN's post norm; the head's image the weights of 1 of the token
// rows' norm before what every normed head's holds (readQwenTargetHead), as
// its GGUFs' plan lays them out. Its norms are of the layout's epsilon, as
// the format reads them, and its post norms of the post norms': the constants
// their kernels are compiled for.
MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                          const QwenTargetFiles &files) {
  return loadQwenTarget<MuseGlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        // Apple7/8's own decode and prefill tiles take Q4_K as stored: the
        // compact uniform form is 1.9.1's for its own kernels.
        if (!backend.capabilities().isApple7Or8()) loader.tryUniformQ4K();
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
          // The matrix and prefill tiles reduce K in different orders.
          // Muse's INT8 KV magnifies that rounding when a lane joins a
          // wider decode. Keep the Q4_K QKV reduction across batches.
          auto &qkv = layer.mixer.inputProjection;
          qkv.keepDecodeMatrix = std::ranges::any_of(qkv.blocks().segments, [](const auto &segment) {
            return segment.formatId == GGUF_FMT_Q4K;
          });
          layer.attentionPostNorm = format.norm(file, hidden, "attention-post-norm", layout.postNormEpsilon);
          layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
          layer.gateProjection = format.projection(file, layout.intermediateSize, hidden, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, hidden, "mlp-up");
          layer.downProjection = format.projection(file, hidden, layout.intermediateSize, "mlp-down");
          layer.ffnPostNorm = format.norm(file, hidden, "ffn-post-norm", layout.postNormEpsilon);
          file.finish();
          result.files.push_back(file.record());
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
            part.gate = layer.gateProjection.rows(backend, {{0, channels}});
            part.up = layer.upProjection.rows(backend, {{0, channels}});
          } else {
            part.gate = format.projection(file, channels, hidden, "mlp-gate-part");
            part.up = format.projection(file, channels, hidden, "mlp-up-part");
          }
          part.down = format.projection(file, hidden, channels, "mlp-down-part");
          file.finish();
          result.files.push_back(file.record());
        }
        if (shares) result.exchange = ops::ExchangeBuffers::create(backend, hidden * QwenTarget::kMostSharedRows);
        if (!layout.heldLo())
          readQwenTargetHead(result, layout, loader, format, [&](WeightFile &file) {
          result.tokenNorm = format.norm(file, hidden, "token-norm");
        });
        return result;
      });
}

const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &) noexcept { return nullptr; }
std::optional<ops::SwiGluProjections> denseFfn(const MuseGlimmerLayerWeights &layer) noexcept { return layer.ffn(); }

SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &) { return {}; }

} // namespace splash::model
