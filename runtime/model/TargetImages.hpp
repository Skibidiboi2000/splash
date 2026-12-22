#pragma once

// What both sources' loaders of a target (GgufTargetLoader,
// SafetensorsTargetLoader) hold alike: the images they planned, each layer's
// then the head's, the embedding's and a table's, which they write into
// memory as a family reads them, and the routed experts' blocks when those
// stream. The loaders differ in their source, their planner and how a
// streamed table's rows are read.

#include "model/ExpertStore.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/SparseRowStore.hpp"
#include "model/WeightImages.hpp"

#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace splash::model {

class TargetImages {
public:
  // A table whose rows stream from the source (a loader's streamTable()):
  // the store that reads them, their format (GGUF_FMT_*), and the record of
  // its image, which the weights' fingerprint takes as when the table loads,
  // as the rows gathered are the same.
  struct StreamedTable final {
    std::shared_ptr<SparseRowStore> store;
    uint32_t format = 0;
    WeightFileRecord record;
  };

  TargetImages(const TargetImages &) = delete;
  TargetImages &operator=(const TargetImages &) = delete;

  // Asks each image opened after it to hold its Q4_K metadata as one F32
  // scale and min term a block (WeightFile::uniformQ4K) where every
  // block_q4_K of the image repeats one 6-bit scale and one 6-bit min over
  // its eight sub-blocks; an image with a block that does not stays Q4_K as
  // written (loadImage). Only a family whose checkpoint stores one scale and
  // zero point a block asks: Muse Glimmer's packed INT4, and the Q4_K GGUF
  // its converter writes of it block for block (GgufPreparation.cpp
  // fractionalBlock). Another family's Q4_K gives each sub-block its own
  // scale and min, which the test would only refuse.
  void tryUniformQ4K() noexcept { uniformQ4K_ = true; }

  // The images begin with the layers this Mac holds, `heldLayers_` of them
  // from trunk layer `layerBase_` (a Mac that runs alone holds them all:
  // GgufTargetPlan::layerLo/layerHi), then the head's, the embedding's and
  // the table's.
  [[nodiscard]] WeightFile layer(uint32_t index) {
    if (index >= heldLayers_) throw WeightStoreError("target layer is out of range");
    return open(index);
  }
  [[nodiscard]] WeightFile head() { return open(heldLayers_); }
  [[nodiscard]] WeightFile embedding() { return open(heldLayers_ + 1); }
  // The image of the table the family adds after the embedding (Qwen3.8-
  // Flash-Next's PLE n-gram table), refused when its rows stream.
  [[nodiscard]] WeightFile table() {
    const gguf::Image *plan = tablePlan();
    if (!plan) throw WeightStoreError("the target has no table");
    if (plan->streamedRows) throw WeightStoreError("the target's table streams");
    return open(heldLayers_ + 2);
  }
  // Whether the routed experts stream, then the store's options and every
  // MoE layer's experts (a block each, those of the layers held here that
  // have them), which read the source's open files. Block b is the MoE layer
  // b of the held layers, from the first held MoE layer on.
  [[nodiscard]] bool streamsExperts() const noexcept { return experts_.memoryBytes != 0; }
  [[nodiscard]] const ExpertStoreOptions &expertStoreOptions() const noexcept { return experts_; }
  [[nodiscard]] StreamedBlocks streamedExperts() const {
    const std::span layers = std::span(*images_).first(heldLayers_);
    // The first MoE block among the layers held: the trunk's first MoE layer,
    // or the run's first when it begins past it.
    const uint32_t firstMoe = std::max(firstMoeLayer_, layerBase_);
    // A run of dense layers alone holds no MoE layer: no experts to stream.
    return {gguf::streamedExperts(layers.subspan(std::min<size_t>(firstMoe - layerBase_, layers.size()))), images_,
            {checkUnchanged_}};
  }
  // The block of the ExpertStore of trunk layer `layer` (streamedExperts):
  // the held MoE layer's, the first held one block 0 (the leading dense
  // layers have none).
  [[nodiscard]] uint32_t expertBlock(uint32_t layer) const noexcept {
    const uint32_t firstMoe = std::max(firstMoeLayer_, layerBase_);
    return layer >= firstMoe ? layer - firstMoe : 0;
  }

protected:
  // The images `images` points to, which the loader plans once constructed,
  // owned with the sources they read; `checkUnchanged` finds those sources
  // unwritten since they were planned. With a table store
  // (table.cacheBytes), the rows of a table the family adds stream instead
  // of loading; with expert memory (experts.memoryBytes), a MoE target's
  // routed experts. 16-bit projections load as `weights` says. The images
  // begin with the layer images of `layerWindow`, [lo, hi) of the trunk's,
  // the first MoE layer's `firstMoeLayer` among them.
  TargetImages(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<std::vector<gguf::Image>> planned,
               std::function<void()> checkUnchanged, std::pair<uint32_t, uint32_t> layerWindow, uint32_t firstMoeLayer,
               SparseRowStoreOptions table, ExpertStoreOptions experts, gguf::Float16Weights weights)
      : backend_(backend), weightImages_(images), images_(std::move(planned)),
        checkUnchanged_(std::move(checkUnchanged)), firstMoeLayer_(firstMoeLayer),
        layerBase_(layerWindow.first), heldLayers_(layerWindow.second),
        table_(std::move(table)), experts_(experts), weights_(weights) {}
  ~TargetImages() = default;

  // What the planner takes: whether experts and a table stream, and how
  // 16-bit projections load.
  [[nodiscard]] gguf::PlanOptions planOptions() const noexcept {
    return {.streamExperts = experts_.memoryBytes != 0, .streamTable = table_.cacheBytes != 0, .weights = weights_};
  }
  // The plan of the table's image, or null for a family without one.
  [[nodiscard]] const gguf::Image *tablePlan() const noexcept {
    const size_t index = heldLayers_ + 2;
    return index < images_->size() ? &(*images_)[index] : nullptr;
  }
  [[nodiscard]] const SparseRowStoreOptions &tableOptions() const noexcept { return table_; }
  // How the streamed table's rows read as --ple-file-cache asks on this Mac
  // (tableFileCacheOf): `planes`, whether every row is built from a
  // quantized tensor's planes.
  [[nodiscard]] TableFileCache tableFileCache(bool planes) const {
    return tableFileCacheOf(table_.fileCache, planes, backend_.capabilities().physicalMemoryBytes);
  }
  // The record of a streamed table's image (StreamedTable::record).
  [[nodiscard]] WeightFileRecord tableRecord(const gguf::Image &plan) const {
    return imageRecord(weightImages_, "target/", plan);
  }

private:
  [[nodiscard]] WeightFile open(size_t index) {
    return loadImage(backend_, weightImages_, "target/", {images_, &(*images_)[index]}, checkUnchanged_, uniformQ4K_);
  }

  metal::MetalBackend &backend_;
  WeightImages &weightImages_;
  std::shared_ptr<std::vector<gguf::Image>> images_;
  std::function<void()> checkUnchanged_;
  // The trunk's first MoE layer, and the layers this Mac holds: its first,
  // `layerBase_`, and how many, `heldLayers_`.
  bool uniformQ4K_ = false;
  uint32_t firstMoeLayer_ = 0;
  uint32_t layerBase_ = 0, heldLayers_ = 0;
  SparseRowStoreOptions table_;
  ExpertStoreOptions experts_;
  gguf::Float16Weights weights_;
};

} // namespace splash::model
