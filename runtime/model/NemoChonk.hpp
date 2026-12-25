#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/LatentExperts.h"
#include "model/ElasticPool.hpp"
#include "model/ExpertStoreStats.hpp"
#include "model/GgufImage.hpp"
#include "model/NemoSplit.hpp"
#include "model/WeightSource.hpp"
#include "ops/PagedKv.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash {
struct ModelRequest;
}

namespace splash::model {

class ShareLink;
class WeightMemory;

struct NemoDraftOptions final {
  uint32_t allowMask = 0;
  float invTemperature = 0.0f;
  uint64_t seed = 0;
  float filterCutoffOffset = 0.0f;
  bool gpuFilterLogits = false;
};

struct NemoFilteredLogits final {
  float maxVal = 0.0f;
  bool nonfinite = false;
  bool overflow = false;
  double sumExp = 0.0;
  std::span<const TextCandidate> candidates;
};

struct NemoProposalDist final {
  uint32_t token = 0;
  std::span<const uint32_t> candidates;
  std::span<const float> probs;
};

struct NemoExpertStreaming final {
  // 0 disables streaming (all routed experts stay resident).
  uint64_t memoryBytes = 0;
  // Minimum floor retained under pressure (0 -> automatic 85% floorShare).
  uint64_t floorBytes = 0;
  // Retain demand decode reads in OS file cache outside memoryBytes (--expert-file-cache).
  bool fileCache = false;
};

struct NemoLaneSubmit final {
  uint32_t lane = 0;
  std::span<const uint32_t> tokens;
  bool last = false;
  std::span<const uint32_t> pages;
  uint32_t proposals = 0;
  NemoDraftOptions options = {};
  uint32_t externalProposals = 0;
};

// A command a split's stage runs, as its plan has it (split::kNemoPlan), and
// what its host steps call for each chunk: `bring` waits for the residual
// streams in stageStreams(), and `take` answers with stageReadouts(). `ended` is
// called once the command is over, failed or not.
struct NemoStageRun final {
  uint32_t rows = 0;
  bool prompt = false, reads = false;
  uint32_t stamp = 0;
  bool tells = false;
  std::function<void(size_t)> bring, take;
  std::function<void()> ended = {};
};

// Resident causal text model supporting up to NemoChonk::maximumLanes
// concurrent lanes. Each lane owns its recurrent state and final logits.
class NemoChonk final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t hiddenWidth = WIDE_WIDTH;
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  static constexpr uint32_t maximumLanes = 8;
  static constexpr uint32_t predictionDepth = 3;
  static constexpr uint32_t firstTextToken = 1000;
  static constexpr uint32_t maxExternalProposals = 7;
  static constexpr std::array<uint32_t, 5> draftTapLayers = {5u, 21u, 39u, 57u, 72u};
  static constexpr bool imageRowSeparators = true;
  static constexpr uint32_t imagePatchPixels = 14;
  static constexpr uint32_t expertLayers = 29;
  static constexpr uint32_t streamedPrefillGroupChunks = 4;
  static bool isResidentRoot(const std::filesystem::path &root);
  static bool trunkIsQ8(const std::filesystem::path &directory);
  static void inspect(const std::filesystem::path &directory, bool vision);
  static void inspectGguf(const std::filesystem::path &targetHeaders, bool vision,
                          std::optional<gguf::WeightModes> *weights = nullptr);
  static void inspectVisionGguf(const std::filesystem::path &visionDirectory, SourceContents contents);
  static void inspectDraft(const std::filesystem::path &configPath);
  // Of a GGUF that stores any routed expert in a low-bit format
  // (gguf::gridFormat): the experts' bytes, which load whole, and what its
  // trunk takes less than the Q8_0 trunk nonExpertBytes counts.
  struct LowBitBytes final {
    uint64_t experts = 0, trunkSaved = 0;
  };
  // None for another checkpoint.
  static std::optional<LowBitBytes> lowBitBytes(const std::filesystem::path &directory);
  static uint64_t minimumExpertMemoryBytes() noexcept;
  static uint64_t totalExpertMemoryBytes() noexcept;
  static uint64_t nonExpertBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                 bool externalDraft = false, uint32_t imagePatches = 0,
                                 bool streamedExperts = false);
  static uint64_t requiredBytes(uint32_t context, uint32_t lanes = 1, bool quantizeTrunk = false,
                                uint64_t expertMemoryBytes = 0, bool externalDraft = false, uint32_t imagePatches = 0);
  // What a Mac of a split takes for its `part` of a GGUF: the weights, its K/V, its lanes and its workspace.
  static uint64_t partBytes(const std::filesystem::path &directory, const NemoPart &part, bool quantizeTrunk,
                            uint32_t context, uint32_t lanes, uint32_t imagePatches);
  // Names the target's tensors, which both Macs of a split must hold alike.
  static std::string identity(const std::filesystem::path &directory);
  static std::vector<uint32_t> dflashPrefillWarmupRows(const DeviceCapabilities &device, uint32_t maxRows);
  NemoChonk(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
            uint32_t imagePatches = 0, uint32_t lanes = 1, bool quantizeTrunk = false,
            NemoExpertStreaming expertStreaming = {},
            std::optional<std::filesystem::path> draftDirectory = std::nullopt, uint32_t prefillChunks = 1,
            NemoPart part = {}, std::shared_ptr<NemoStageLink> stage = {});
  ~NemoChonk();
  void preparePipelines();
  WeightMemory &weightMemory() noexcept;
  void setKvMemory(WeightMemory *kv) noexcept;
  void releaseKvHistory();
  void restoreKvHistory(const metal::AllocationAdmission &admit);
  [[nodiscard]] bool kvHistoryReleased() const noexcept;
  [[nodiscard]] std::span<ElasticPool *const> pools() noexcept;
  [[nodiscard]] std::optional<ExpertStoreStats> expertStoreStats() const;
  [[nodiscard]] bool streamsExperts() const noexcept;
  [[nodiscard]] bool hasPredictor() const noexcept;
  [[nodiscard]] bool hasExternalDraft() const noexcept;
  [[nodiscard]] uint32_t maxProposals() const noexcept;
  uint64_t visionArenaBytes() const noexcept;
  [[nodiscard]] uint32_t lanes() const noexcept;
  [[nodiscard]] uint32_t context() const noexcept;
  [[nodiscard]] uint32_t poolPages() const noexcept;
  // The Metal command buffers a prompt chunk of a budget's rows takes at least, a block each, or one.
  [[nodiscard]] uint32_t prefillBuffers() const noexcept;
  [[nodiscard]] const NemoPart &part() const noexcept;
  // The connection of a split's head to its stage, else none.
  [[nodiscard]] const std::shared_ptr<NemoStageLink> &stage() const noexcept;
  void reset(bool predict = false, uint32_t lane = 0);
  // Stages the images the lane's restored prefix does not cover: checks them
  // and takes their pixels and memory, but encodes none. A few dozen encodes
  // outlast the engine loop's stall budget, so each is a command of its own
  // (encodeImage) ahead of the prefill that reaches the image.
  void prepareImages(const ModelRequest &request, uint32_t lane = 0);
  // The staged images that begin before prompt position `end`.
  [[nodiscard]] uint32_t stagedImages(uint32_t lane, uint32_t end) const;
  // Encodes the lane's next staged image; finishImage follows its completion
  // and lets go of the pixels.
  [[nodiscard]] metal::CommandTicket encodeImage(uint32_t lane, metal::CommandCompletion completion = {});
  void finishImage(uint32_t lane);
  void dropImages(uint32_t lane = 0);
  using DraftOptions = NemoDraftOptions;
  using LaneSubmit = NemoLaneSubmit;
  enum class Phase { Prefill, Decode };
  [[nodiscard]] metal::CommandTicket submitBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                                 Phase phase);
  [[nodiscard]] uint32_t proposal(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] uint32_t dflashProposalCount(uint32_t lane = 0) const;
  [[nodiscard]] NemoProposalDist proposalDist(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] uint32_t verifiedArgmax(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::span<const float> verifiedLogits(uint32_t index, uint32_t lane = 0) const;
  [[nodiscard]] std::optional<NemoFilteredLogits> verifiedFiltered(uint32_t index, uint32_t lane = 0) const;
  void commit(uint32_t acceptedProposals, uint32_t lane = 0, bool copyLogits = true);
  void finishStep(uint32_t lane = 0, bool copyLogits = true);
  [[nodiscard]] std::span<const float> logits(uint32_t lane = 0) const;
  // Of the blocks this Mac holds.
  [[nodiscard]] uint64_t pageBytes() const noexcept;
  static uint64_t stateSnapshotBytes(bool externalDraft = false);
  [[nodiscard]] uint64_t snapshotBytes() const noexcept;
  // The state goes to `dst`; a split's head also returns its stage's part, which goes back in with it.
  [[nodiscard]] std::shared_ptr<const NemoStageLink::State> captureState(uint32_t lane, std::span<uint8_t> dst) const;
  void restoreState(uint32_t lane, uint32_t boundary, std::span<const uint8_t> src, const NemoStageLink::State *stage,
                    bool predict);
  static constexpr uint32_t pageCount(uint32_t context) {
    // The engine reserves a complete verify block at the last position,
    // even for a target that uses only its first row.
    return (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  static constexpr uint32_t poolPageCount(uint32_t context, uint32_t lanes = 1) {
    const uint64_t maxPages = pageCount(maximumContext);
    const uint64_t scaled = uint64_t{lanes ? lanes : 1u} * pageCount(context);
    return static_cast<uint32_t>(scaled < maxPages ? scaled : maxPages);
  }
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);
  [[nodiscard]] std::span<const float> append(std::span<const uint32_t> tokens);
  [[nodiscard]] uint32_t length(uint32_t lane = 0) const noexcept;

  // The connection the rows of the experts the Macs lend each other cross
  // (NemoPart::lends), which this owns from then on; -1 ends it.
  void setShareConnection(int fd);
  [[nodiscard]] ShareLink *shareLink() const noexcept;
  // Why rows that crossed it cannot be trusted, or "" while they can.
  [[nodiscard]] std::string exchangeFailure() const;
  // A split's stage runs its head's commands (serveNemoStage).
  void setStagePages(uint32_t lane, uint32_t first, std::span<const uint32_t> pages);
  [[nodiscard]] metal::CommandTicket submitStage(std::span<const split::NemoLane> lanes, const NemoStageRun &run);
  // Where chunk `chunk` of a command takes its residual streams: one of
  // stageBuffers() buffers in turn, free once the chunk before in it was taken.
  [[nodiscard]] uint32_t stageBuffers() const noexcept;
  // The patches an image may have as the model was built with, past what the encoder's sides hold too, which both Macs
  // know; 0 without the encoder.
  [[nodiscard]] uint32_t stageImagePatches() const noexcept;
  [[nodiscard]] std::span<uint8_t> stageStreams(uint32_t chunk, uint32_t rows);
  // The last `back` of `rows` rows' readouts.
  [[nodiscard]] std::span<const uint8_t> stageReadouts(uint32_t rows, uint32_t back) const;
  void commitStage(uint32_t lane, uint32_t rows);
  [[nodiscard]] std::vector<uint8_t> encodeStageImage(uint32_t height, uint32_t width, std::span<const uint8_t> pixels);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
