#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightMemory.hpp"

#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace splash::model {

// A target with its own predictor has no external draft. Each lane owns its
// recurrent state. After preemption the engine replays the committed tokens,
// so no page alone is a reusable prompt.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr std::string_view family = NemoChonk::family;
  static constexpr uint32_t maximumContext = NemoChonk::maximumContext;
  static constexpr uint32_t maximumLanes = NemoChonk::maximumLanes;
  static constexpr uint32_t vocabulary = NemoChonk::vocabulary;
  static constexpr bool imageRowSeparators = NemoChonk::imageRowSeparators;
  static constexpr uint32_t imagePatchPixels = NemoChonk::imagePatchPixels;
  using ExpertStreaming = NemoExpertStreaming;
  // Of a split: the blocks a Mac holds, and a head's connection to its stage.
  using Part = NemoPart;
  using StageLink = NemoStageLink;
  static std::string identity(const std::filesystem::path &directory) { return NemoChonk::identity(directory); }
  static bool trunkIsQ8(const std::filesystem::path &directory) { return NemoChonk::trunkIsQ8(directory); }
  static std::optional<NemoChonk::LowBitBytes> lowBitBytes(const std::filesystem::path &directory) {
    return NemoChonk::lowBitBytes(directory);
  }
  static uint64_t minimumExpertMemoryBytes() noexcept { return NemoChonk::minimumExpertMemoryBytes(); }
  static uint64_t totalExpertMemoryBytes() noexcept { return NemoChonk::totalExpertMemoryBytes(); }
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                 bool externalDraft = false, uint32_t imagePatches = 0,
                                 bool streamedExperts = false) {
    return NemoChonk::nonExpertBytes(context, lanes, quantizeTrunk, externalDraft, imagePatches, streamedExperts);
  }
  static uint64_t partBytes(const std::filesystem::path &directory, const NemoPart &part, bool quantizeTrunk,
                            uint32_t context, uint32_t lanes, uint32_t imagePatches) {
    return NemoChonk::partBytes(directory, part, quantizeTrunk, context, lanes, imagePatches);
  }
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                uint64_t expertMemoryBytes = 0, bool externalDraft = false, uint32_t imagePatches = 0);
  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  uint32_t imagePatches, uint32_t lanes = 1, bool quantizeTrunk = false,
                  NemoExpertStreaming expertStreaming = {},
                  std::optional<std::filesystem::path> draftDirectory = std::nullopt,
                  metal::AllocationAdmission admit = metal::admittedWithin, NemoPart part = {},
                  std::shared_ptr<NemoStageLink> stage = {});
  ~ResidentDecoder() override;
  void checkHealth() override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] uint32_t prefillCommandBuffers() const noexcept override { return model_.prefillBuffers(); }
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t id, uint32_t boundary,
                                            std::shared_ptr<const CompositeState> state, bool restoreDraft,
                                            std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens,
                                                 metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept override { return model_.pools(); }
  [[nodiscard]] std::optional<ExpertStoreStats> expertStoreStats() const { return model_.expertStoreStats(); }
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                            std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  void preparePipelines() { model_.preparePipelines(); }
  // Runs a split's first commands before any request: both Macs wire their weights, and build what a step needs.
  void warmUp();
  // Serves a split's head that connected on `fd` through this stage's blocks (serveNemoStage()).
  void serveStage(const std::string &identity, int fd, std::mutex &turn);
  [[nodiscard]] NemoChonk &target() noexcept { return model_; }
  WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }
  void setKvMemory(WeightMemory *kv) noexcept { model_.setKvMemory(kv); }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Sequence;
  ModelTelemetry telemetry_;
  uint32_t lanes_;
  uint32_t commandRows_;
  uint32_t pages_;
  uint32_t maxCachedStates_;
  std::shared_ptr<std::atomic<uint32_t>> liveStates_;
  bool allocated_ = false;
  metal::AllocationAdmission admit_;
  NemoChonk model_;
  std::vector<std::optional<uint64_t>> laneOwner_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
