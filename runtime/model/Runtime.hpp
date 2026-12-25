#pragma once

#include "metal/abi/VerifyTree.h"
#include "model/ModelFactory.hpp"
#include "model/SplitWire.hpp"
#include "model/VerifyBudget.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class RuntimeInstrumentation;

class Runtime final : public RuntimeModel {
public:
  explicit Runtime(RuntimeContext context);
  ~Runtime() override;
  void checkHealth() override;
  [[nodiscard]] std::optional<uint32_t> statesToActivate() const noexcept override;
  [[nodiscard]] uint64_t idleBufferBytes(uint32_t evictedStates, bool afterStart,
                                         bool keepLane) const noexcept override;
  [[nodiscard]] uint64_t startStateBytes() const noexcept override;
  [[nodiscard]] uint64_t imageStartBytes(const ModelRequest &request) const override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t first,
                                        uint32_t passesLeft) const override;
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept override;
  [[nodiscard]] WeightMemory *stepScratch() noexcept override;

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  // Direct native-oracle entry point. Production admission uses
  // begin() and installs its cache-aware plan explicitly.
  void beginColdRequest(const ModelRequest &request, uint32_t stateLane);
  [[nodiscard]] StateAdmission
  begin(const ModelRequest &request) override;
  void suspend(uint64_t requestId) override;
  [[nodiscard]] StateAdmission
  resume(const ModelRequest &request) override;
  [[nodiscard]] std::unique_ptr<StateRestore> beginRestore(
      uint64_t requestId, uint32_t boundary,
      std::shared_ptr<const CompositeState> state, bool restoreDraft,
      std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t requestId, DraftContextPlan plan) override;
  [[nodiscard]] std::vector<ModelStepResult>
  prefill(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion) override;
  [[nodiscard]] std::vector<ModelStepResult>
  decode(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::shared_ptr<StateReservation>
  reserveState(uint64_t requestId, uint32_t tokens, metal::AllocationFailure &refusal) override;
  [[nodiscard]] bool capturesInDecode() const noexcept override;
  [[nodiscard]] uint32_t decodeCycles() const noexcept override;
  [[nodiscard]] std::shared_ptr<StateReservation> borrowReply(uint64_t requestId) override;
  [[nodiscard]] uint32_t stagedReply(uint64_t requestId) const noexcept override;
  [[nodiscard]] std::shared_ptr<const CompositeState>
  finishReply(uint64_t requestId, const std::function<void(uint64_t)> &fund) override;
  [[nodiscard]] std::shared_ptr<const CompositeState>
  snapshot(uint64_t requestId) override;
  [[nodiscard]] bool canSnapshotToDisk() const noexcept override;
  [[nodiscard]] std::unique_ptr<StateOffload>
  snapshotToDisk(uint64_t requestId, std::function<void()> completion) override;
  [[nodiscard]] uint64_t stagingShortfall(uint64_t requestId, uint32_t pages) const override;
  [[nodiscard]] uint64_t hotFloorBytes(uint32_t lanes) const override;
  [[nodiscard]] uint64_t hotFloorShortfall(std::span<const uint64_t> requestIds) const override;
  [[nodiscard]] ModelMemoryAdmission reserveSpilledReads(uint64_t requestId, SpilledReadNeed need) override;
  [[nodiscard]] uint64_t releaseIdleBuffer(bool keepLane) noexcept override;
  [[nodiscard]] std::optional<std::string>
  provideMask(uint64_t requestId, std::span<const uint32_t> words, std::span<const uint32_t> forced) override;
  [[nodiscard]] uint32_t prefillCommandBuffers() const noexcept override;
  [[nodiscard]] uint32_t prefillTailAlignment() const noexcept override;
  void end(uint64_t requestId) override;

  // A stage's prompt chunk (a split's lo > 0): one command over this Mac's
  // layers for the head's sequence `seq`, at `pos` with `rows` rows, whose
  // state the target's stage hooks copy in and out.
  void runStagePass(int seq, int pos, uint32_t rows);
  // A stage's decode step over the lanes the wire carried (the tree rows and
  // each lane's sequence, position and rows), `rows` rows in all, each lane
  // of at most `lane_cap`.
  void runStageDecode(std::span<const split::StageLane> lanes, std::span<const SplashTreeRow> tree, uint32_t rows,
                      uint32_t lane_cap, std::optional<uint32_t> stamp);
  // Puts the stage's part of a state the head restores into the sequence;
  // false where this Mac does not hold it.
  [[nodiscard]] bool restoreStage(int seq, uint32_t state, uint32_t tokens);
  void serveStage(int fd, std::mutex &turn) override;
  // A stage's answer to a head's hello, whether its passes follow; and one of
  // those passes (serveStage).
  bool answerHello(int fd);
  void runStageMessage(const split::Header &h, std::span<const uint8_t> payload, std::vector<uint8_t> &answer,
                       std::vector<uint8_t> &kept);

  [[nodiscard]] std::vector<uint32_t> prefillRowClasses() const override;
  [[nodiscard]] std::string activationsDescription(uint32_t contextTokens) const override;
  [[nodiscard]] WarmupStepResult warmupPrefill(uint32_t rows) override;
  [[nodiscard]] WarmupStepResult
  warmupDecodeBatch(uint32_t width) override;
  [[nodiscard]] WarmupStepResult prepareDecodeBatch(uint32_t width) override;
  [[nodiscard]] WarmupStepResult
  warmupCompositeStateRestore() override;
  [[nodiscard]] ModelMemoryActual
  actualRuntimeMemory() const override;

  [[nodiscard]] ModelTelemetry
  telemetry() const noexcept override;
  void setAneFfn(ops::AneFfn *split) override;
  void withPrefillFfn(const PrefillFfnUse &use) override;

private:
  // The state lane of a resident request; the storage checks that its
  // committed state can be cached.
  [[nodiscard]] uint32_t residentLane(uint64_t requestId) const;
  void finishRestore(uint64_t requestId, uint32_t boundary, bool restoreDraft);
  void prepareWarmupDecode(uint64_t requestId, uint32_t anchor);
  // A decode warmup's or a step measurement's lanes, cold, each one of
  // `items`, a prefill item of its request id and pages: lane k on state lane
  // lanes - 1 - k, its prompt the token k, its answer and flags `request`'s;
  // their prompts in one prefill command, then each anchor forced
  // (prepareWarmupDecode).
  void beginWarmupLanes(ModelRequest request, std::span<const ModelBatchItem> items);
  // The step costs of `width` lanes on this machine (StepCosts::measure),
  // from passes of a cycle of each of their points.
  void measureDecodeSteps(uint32_t width);
  [[nodiscard]] StateAdmission beginAt(const ModelRequest &request,
                                       uint32_t stateLane);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  prefillAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
               std::function<void()> completion);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  decodeAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion);

  // The head's sequence as a request of this stage, its rows from position 0
  // to `end`: one the stage has not seen yet is begun.
  void beginStageRequest(uint64_t requestId, size_t end);

  friend class RuntimeInstrumentation;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
