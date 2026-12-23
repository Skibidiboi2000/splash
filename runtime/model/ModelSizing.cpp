#include "model/ModelSizing.hpp"

#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/ModelFactory.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"

#include <algorithm>
#include <span>
#include <vector>

namespace splash::model {
namespace {

// The prompt whose table rows an automatic row cache holds, every id its
// stages read: a cache hits only rows read before, and a 128K-token prompt
// reads about 1.1M distinct rows of its 2M ids. A larger cache hits no more
// often (Qwen3.8-Flash-Next, 256 MiB to 2 GiB), while each GiB more in the
// expert store makes a 24 GB Mac decode 11-23% faster: the rest goes to the
// experts.
constexpr uint64_t kTableShareTokens = 128 * 1024;

uint64_t loadedBytes(std::span<const gguf::Image> images) {
  uint64_t bytes = 0;
  for (const gguf::Image &image : images)
    bytes += gguf::loadedBytes(image);
  return bytes;
}

// What a target of `layout` whose images `plan` plans for what streams
// takes, while their sources are open: what loads while every part `streams`
// lets stream does, and what each such part adds where it loads instead,
// the routed experts' slot table with them. Its images begin with
// `layerImages` layer images, the first MoE layer's `firstMoeLayer`; a Mac
// that holds trunk layers [layerLo, layerHi) of them sizes those alone.
template <class Layout, class PlanAll>
StreamableWeights targetWeights(const Layout &layout, const PlanAll &planAll, gguf::PlanOptions streams,
                                uint32_t layerImages, uint32_t firstMoeLayer, uint32_t layerLo = 0,
                                uint32_t layerHi = 0) {
  // The planners give every layer's image; a dense layer another Mac holds
  // loads nothing here. A MoE target's stay counted: their experts, sized for
  // the run alone, would load whole and leave the step the cost line prices.
  const auto plan = [&](gguf::PlanOptions options) {
    std::vector<gguf::Image> images = planAll(options);
    const uint32_t hi = layerHi ? layerHi : layerImages;
    for (uint32_t index = 0; layout.ffnKind == QwenFfnKind::Dense && index < layerImages; ++index)
      if (index < layerLo || index >= hi) images[index] = gguf::Image{};
    return images;
  };
  streams.streamExperts = streams.streamExperts && layout.ffnKind == QwenFfnKind::SparseMoe;
  StreamableWeights result;
  std::vector<gguf::Image> streamed;
  try {
    streamed = plan(streams);
  } catch (const GgufError &error) {
    if (!streams.streamTable)
      throw;
    // A table that cannot stream loads with the weights; whatever else
    // failed, the plan without it fails again.
    result.tableRefusal = error.what();
    streams.streamTable = false;
    streamed = plan(streams);
  }
  result.loadedBytes = loadedBytes(streamed);
  for (const gguf::Image &image : streamed)
    if (image.streamedRows) {
      result.tableBytes =
          loadedBytes(plan({.streamExperts = streams.streamExperts, .weights = streams.weights})) - result.loadedBytes;
      const SparseRowStoreOptions rows = streamedTableRows(layout);
      result.tableRowBytes = image.streamedRows->rowBytes;
      const uint64_t working =
          SparseRowStore::workingBytes(image.streamedRows->rowBytes, rows.prefetchRows, rows.stageRows);
      result.tableMinimumBytes = working + SparseRowStore::cacheBytesFor(1, image.streamedRows->rowBytes);
      // A stage takes a prefill chunk's ids (SparseRowStoreOptions::stageRows).
      result.tableShareBytes =
          working + SparseRowStore::cacheBytesFor(
                        kTableShareTokens / ExecutionLimits::prefillTokenBudget * rows.stageRows,
                        image.streamedRows->rowBytes);
    }
  if (streams.streamExperts) {
    result.expertBytes =
        loadedBytes(plan({.streamTable = result.tableBytes != 0, .weights = streams.weights})) - result.loadedBytes +
        residentExpertSlotsBytes(layout.experts);
    StreamedBlocks blocks;
    // The layers this Mac holds, from their first MoE block on.
    const uint32_t hi = layerHi ? layerHi : layerImages;
    const uint32_t moeFirst = std::max(layerLo, firstMoeLayer);
    blocks.blocks = gguf::streamedExperts(std::span(streamed).subspan(moeFirst, hi > moeFirst ? hi - moeFirst : 0));
    result.expertMinimumBytes = ExpertStore::minimumBytes(blocks, layout.moeBlockShape());
  }
  return result;
}

} // namespace

StreamableWeights streamableWeights(const std::filesystem::path &root, const ModelDescriptor &descriptor,
                                    gguf::PlanOptions streams, bool apple7Or8, uint32_t splitLo,
                                    uint32_t splitHi) {
  StreamableWeights result = std::visit(
      [&](const auto &layout) {
        const std::filesystem::path directory = root / "target";
        if (descriptor.targetSource == TargetSource::Gguf) {
          const OpenGguf target(findTargetGgufs(directory));
          GgufTargetPlan plan = ggufTargetPlan(layout);
          plan.layerLo = splitLo;
          plan.layerHi = splitHi;
          return targetWeights(
              layout,
              [&](gguf::PlanOptions options) { return plan.images(target.file(), readingValues(options)); },
              streams, plan.layerImages, plan.firstMoeLayer, splitLo, splitHi);
        }
        const SafetensorsCheckpoint checkpoint(directory, SourceContents::Files, &descriptor.oqh);
        const SafetensorsTargetPlan plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
        return targetWeights(
            layout,
            [&](gguf::PlanOptions options) { return plan.images(checkpoint, readingValues(options)).images; },
            streams, plan.layerImages, plan.firstMoeLayer, splitLo, splitHi);
      },
      descriptor.target);
  if (apple7Or8) {
    if (const auto *inkling = std::get_if<Inkling2LoopLayout>(&descriptor.target)) {
      result.adapter.emplace(root, *inkling);
      result.loadedBytes += result.adapter->bytes();
    }
  }
  result.loadedBytes += draftImageBytes(root / "draft", descriptor.draft);
  if (descriptor.loopAdapter)
    result.loadedBytes += qwen4LoopImageBytes(*descriptor.loopAdapter, std::get<Qwen4ExpLayout>(descriptor.target));
  if (descriptor.lora)
    result.loadedBytes += loraAdapterBytes(
        root / "lora", *descriptor.lora,
        std::visit([](const auto &layout) { return loraTargetShapes(layout); }, descriptor.target));
  // The tower's image as its source writes it: an Inkling mmproj's Q8_0
  // projections make its image 329 MiB against the BF16 one's 610.
  if (const auto vision = planVisionLoader(root, descriptor)) result.loadedBytes += vision->image().bytes;
  return result;
}

} // namespace splash::model
