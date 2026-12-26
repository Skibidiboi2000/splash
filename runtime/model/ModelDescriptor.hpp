#pragma once

#include "DFlashDraft.hpp"
#include "Flint.hpp"
#include "GgufImage.hpp"
#include "Inkling2Loop.hpp"
#include "Model.hpp"
#include "MuseGlimmer.hpp"
#include "Qwen3_6Moe.hpp"
#include "Qwen3_8.hpp"
#include "Qwen4Exp.hpp"
#include "RopeScaling.hpp"
#include "SafetensorsCheckpoint.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

namespace splash::model {

using TargetLayout = std::variant<Qwen3_8Layout, Qwen3_6MoeLayout, Qwen4ExpLayout, FlintLayout, Inkling2LoopLayout,
                                  MuseGlimmerLayout>;

// In the order refusals name them.
inline constexpr std::tuple kFamilies{Qwen3_8Layout{},  Qwen3_6MoeLayout{}, kQwen3_5_122BLayout,  Qwen4ExpLayout{},
                                      kQwen4_35BLayout, FlintLayout{},      Inkling2LoopLayout{}, MuseGlimmerLayout{}};
static_assert(std::apply([](const auto &...family) { return ((family.attentionNormMean > 0.0F) && ...); },
                         kFamilies),
              "every family states its attentionNormMean, by which its safetensors checkpoints' norm storage is told");

template <class Use> constexpr void forEachFamily(Use use) {
  std::apply([&](const auto &...family) { (use(family), ...); }, kFamilies);
}

// Zero is no source: a descriptor that leaves one unset is not valid.
enum class TargetSource : uint8_t { Safetensors = 1, Gguf };
enum class VisionSource : uint8_t { Safetensors = 1, Gguf, None };

// A module's update is `scale` B (A x), scale = alpha / rank, or alpha / sqrt(rank) with rsLora;
// PEFT's patterns override rank and alpha for the modules they match.
struct LoraAdapterLayout final {
  LoraAdapterLayout() = default;
  LoraAdapterLayout(uint32_t moduleRank, float moduleScale)
      : rank(moduleRank), scale(moduleScale), alpha(double(moduleScale) * moduleRank) {}
  uint32_t rank = 0;
  float scale = 0.0f;
  double alpha = 0.0;
  bool rsLora = false;
  std::map<std::string, uint32_t> rankPattern;
  std::map<std::string, double> alphaPattern;
  static constexpr uint32_t kMaximumRank = 256;
  bool operator==(const LoraAdapterLayout &) const = default;
};

struct ModelDescriptor final {
  std::string name;
  TargetLayout target;
  DFlashDraftLayout draft;
  ops::VisionLayout vision;
  ModelCapabilities capabilities;
  kv::Layout targetKvLayout;
  CompositeStateLayout stateLayout;
  TargetSource targetSource{};
  VisionSource visionSource{};
  std::vector<gguf::IntegerScheme> integerSchemes;
  // The trellis modules in an otherwise ordinary MLX checkpoint.
  OqhManifest oqh;
  // SHA-256 of the assembly's model.json, which names the digest of every source file.
  std::string sourceIdentity;
  // The SHA-256 of its weight files' digests and its configurations': the same on
  // every Mac that holds the same model, wherever it lies. The record names the
  // Hub's small files by another digest than a local copy's (install/assembly.py
  // _digest), so these are read.
  std::string contentIdentity;
  // The target's RoPE scaling (servedFor), which stretches the window
  // capabilities states beyond the layout's native one.
  RopeScaling ropeScaling;
  std::optional<std::filesystem::path> loopAdapter;
  std::optional<LoraAdapterLayout> lora;

  [[nodiscard]] bool hasVision() const noexcept {
    return visionSource != VisionSource::None;
  }
  [[nodiscard]] std::string_view family() const noexcept {
    return std::visit([](const auto &layout) { return layout.family; }, target);
  }
  // Of --activations as `given`, or of the family's default.
  [[nodiscard]] ops::Int8Activations activations(std::optional<ops::Int8Activations> given = {}) const noexcept {
    return std::visit([&](const auto &layout) {
      const ops::Int8Activations value = given.value_or(layout.activations);
      return value == ops::Int8Activations::On && layout.int8EveryStep ? ops::Int8Activations::EveryStep : value;
    }, target);
  }
  [[nodiscard]] kv::Formats kvFormats() const noexcept {
    return std::visit([](const auto &layout) { return layout.kvFormats; }, target);
  }
  // Whether this Mac holds a run of the target's layers, the rest another Mac's
  // (heldBy).
  [[nodiscard]] bool split() const noexcept {
    return std::visit([](const auto &layout) { return layout.heldLayers() != layout.layers; }, target);
  }
  [[nodiscard]] bool valid() const noexcept;
};

// Why `model` does not take `format`, naming the families that do; none where it does.
[[nodiscard]] std::optional<std::string> kvFormatRefusal(const ModelDescriptor &model, kv::Format format);

[[nodiscard]] ModelDescriptor makeModelDescriptor(std::string name,
                                                  TargetLayout target,
                                                  DFlashDraftLayout draft,
                                                  ops::VisionLayout vision,
                                                  TargetSource targetSource,
                                                  VisionSource visionSource);
[[nodiscard]] ModelDescriptor
inspectModelRoot(const std::filesystem::path &root);
// Throws std::invalid_argument naming every adapter_config.json key Splash does not apply.
[[nodiscard]] LoraAdapterLayout loraAdapterLayout(const std::filesystem::path &directory);
// `model` for a context of `contextTokens` (zero for auto), with YaRN past its native window.
// Throws std::invalid_argument past the family's largest, or for a model already scaled.
[[nodiscard]] ModelDescriptor servedFor(ModelDescriptor model, uint32_t contextTokens);
// `model` with the loop in `adapter`. Throws for a target other than a Qwen4 or a loop Splash does not run.
[[nodiscard]] ModelDescriptor withLoopAdapter(ModelDescriptor model, const std::filesystem::path &adapter);
// `model` as a Mac of a layer split holds it: the trunk's layers
// [first, end), a head's from its first one on or a stage's through its last,
// whose images alone it loads and whose KV and state its layouts are.
// std::invalid_argument for any other run, one that parts the head from a
// layer that reads the prompt's tokens, or a target that does not split.
[[nodiscard]] ModelDescriptor heldBy(ModelDescriptor model, uint32_t first, uint32_t end);
// The model of such a Mac as --split-share says how both run its layers' dense
// FFNs in a decode step (QwenHybridLayout::sharedChannels): "off", each Mac its
// own layers' whole; a count, the channels the Mac that holds a layer runs; or
// "auto", its family's own count where this Mac `shares` by default (Apple7/8,
// where it was measured, with roomToShare) and off elsewhere. Throws std::invalid_argument for
// anything else, for a count a family whose FFNs are not shared is given, and
// for one that does not leave each Mac whole blocks.
[[nodiscard]] ModelDescriptor sharing(ModelDescriptor model, std::string_view share, bool shares);
// Whether the Mac of `held` (heldBy), a GGUF under `modelRoot`, takes the parts
// of the other's FFNs beside its own layers unasked, with `maxMemoryBytes` for
// the engine or 0 for what it gives by itself: its layers' share of the file,
// the parts, under a quarter of it (3.3 GiB of Muse Glimmer's INT4-Q4_K, which a
// Mac that just holds its layers would take from the context), and 8 GiB for the
// draft, the context and the scratch. A 32 GB Mac does for that file.
// `physicalMemoryBytes` is this Mac's memory, or 0 to look.
[[nodiscard]] bool roomToShare(const ModelDescriptor &held, const std::filesystem::path &modelRoot,
                               uint64_t maxMemoryBytes, uint64_t physicalMemoryBytes = 0);
// What the head `model` asks of its stage, `units` pages a KV block at most.
[[nodiscard]] SocketRemote::Needs stageNeeds(const ModelDescriptor &model, uint32_t units);

// What the installer reports of a family to the app (the engine's families command).
struct FamilyFacts final {
  std::string_view family;
  bool experts = false;
  bool recurrentState = false;
  bool pleTable = false;
  bool sparseKv = false;
  bool denseFfn = false;
  uint32_t contextTokens = 0;
  uint32_t maximumContextTokens = 0;
  std::string_view activations = "auto";
  kv::Formats kvFormats = kv::kElementFormats;
};

// In kFamilies' order.
[[nodiscard]] std::vector<FamilyFacts> familyFacts();

// The model-check command, run before any weight download: returns the family, or throws as a start
// would. *weights stays unset without targetHeaders, the target's files or headers.
[[nodiscard]] std::string_view
inspectSourceConfiguration(std::string_view targetFormat, std::string_view visionFormat,
                           const std::filesystem::path &config,
                           const std::optional<std::filesystem::path> &targetHeaders,
                           const std::optional<std::filesystem::path> &draft,
                           std::optional<gguf::WeightModes> *weights = nullptr);

// The vision-check command. Only whole files, not headers, show a weight that is not exactly a BF16.
void checkVisionSource(std::string_view targetFormat, std::string_view visionFormat,
                       const std::filesystem::path &config, const std::filesystem::path &root,
                       SourceContents contents);

// By these the installer tells a vision tower's shards from the target's.
[[nodiscard]] std::span<const std::string_view> visionTensorPrefixes() noexcept;

} // namespace splash::model
