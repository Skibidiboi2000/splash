#include "AppleSevenEight.hpp"
#include "AwakeClock.hpp"
#include "LegacyWeightCache.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "VideoFrames.hpp"
#include "engine/FdTransport.hpp"
#include "engine/Bootstrap.hpp"
#include "engine/Json.hpp"
#include "engine/MemoryPlan.hpp"
#include "engine/NativeArguments.hpp"
#include "model/ModelDescriptor.hpp"

#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <mach/mach_error.h>
#include <sysexits.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits.h>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifndef SPLASH_BUILD_ID
#error "production build requires the generated BuildIdentity.hpp"
#endif

namespace splash {
namespace {

// One observer spans bootstrap and serving. The dispatch queue only records
// pressure and wakes control; all allocation/reclaim decisions stay on the
// native thread. RAII also covers failed or interrupted startup.
class MemoryPressureMonitor final {
public:
  explicit MemoryPressureMonitor(std::function<void()> notify)
      : pending_(std::make_shared<std::atomic<engine::MemoryPressure>>(
            engine::MemoryPressure::Normal)),
        queue_(dispatch_queue_create("com.splash.memory-pressure",
                                     DISPATCH_QUEUE_SERIAL)) {
    source_ = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL, queue_);
    if (!source_)
      throw std::runtime_error("unable to create memory-pressure monitor");
    const auto pending = pending_;
    const auto source = source_;
    dispatch_source_set_event_handler(source_, ^{
      const unsigned long event = dispatch_source_get_data(source);
      engine::MemoryPressure pressure = engine::MemoryPressure::Normal;
      if (event & DISPATCH_MEMORYPRESSURE_CRITICAL)
        pressure = engine::MemoryPressure::Critical;
      else if (event & DISPATCH_MEMORYPRESSURE_WARN)
        pressure = engine::MemoryPressure::Warning;
      pending->store(pressure, std::memory_order_release);
      notify();
    });
    dispatch_activate(source_);
    timer_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    if (!timer_) {
      dispatch_source_cancel(source_);
      dispatch_sync(queue_, ^{});
      throw std::runtime_error("unable to create memory-pressure timer");
    }
    // Notifications are coarse. The same safe-point control handler also
    // samples live host headroom twice a second, without dispatch-thread IO.
    dispatch_source_set_timer(
        timer_, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC),
        500 * NSEC_PER_MSEC, 100 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(timer_, ^{ notify(); });
    dispatch_activate(timer_);
  }
  ~MemoryPressureMonitor() {
    dispatch_source_cancel(timer_);
    dispatch_source_cancel(source_);
    dispatch_sync(queue_, ^{});
  }
  MemoryPressureMonitor(const MemoryPressureMonitor &) = delete;
  MemoryPressureMonitor &operator=(const MemoryPressureMonitor &) = delete;
  [[nodiscard]] engine::MemoryPressure pressure() const noexcept {
    // Notifications select individual processes and may arrive late. Sample
    // the current system level at the same safe points as host availability.
    return engine::querySystemMemoryPressure().value_or(
        pending_->load(std::memory_order_acquire));
  }

private:
  std::shared_ptr<std::atomic<engine::MemoryPressure>> pending_;
  dispatch_queue_t queue_;
  dispatch_source_t source_;
  dispatch_source_t timer_;
};

// Keeps the Mac from sleeping automatically while held, as `caffeinate -i`
// does: the display may still sleep, and the lid, the Sleep command or a low
// battery still sleep the Mac; requests continue when it wakes. Without the
// assertion the engine serves on and says so once.
class IdleSleepAssertion final {
public:
  IdleSleepAssertion() = default;
  ~IdleSleepAssertion() { hold(false); }
  IdleSleepAssertion(const IdleSleepAssertion &) = delete;
  IdleSleepAssertion &operator=(const IdleSleepAssertion &) = delete;

  void hold(bool held) noexcept {
    if (held == (assertion_ != kIOPMNullAssertionID))
      return;
    if (!held) {
      IOPMAssertionRelease(assertion_);
      assertion_ = kIOPMNullAssertionID;
      return;
    }
    const IOReturn result = IOPMAssertionCreateWithName(
        kIOPMAssertPreventUserIdleSystemSleep, kIOPMAssertionLevelOn,
        CFSTR("Splash is serving a request"), &assertion_);
    if (result == kIOReturnSuccess)
      return;
    assertion_ = kIOPMNullAssertionID;
    if (reported_)
      return;
    reported_ = true;
    logLine("Splash cannot keep the Mac awake while requests run (",
            mach_error_string(result), "); it may sleep during one.");
  }

private:
  IOPMAssertionID assertion_ = kIOPMNullAssertionID;
  bool reported_ = false;
};

void printUsage(std::string_view executable) {
  const std::string command(executable);
  writeStderrLine(
      "usage: " + command +
      " serve-native MODEL_DIRECTORY"
      " MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto [MAX_CACHE_DISK_BYTES]"
      " [--kv-format int8|bf16|nvfp4|q4_gs32_zpf16] [--state-format fp32|bf16] [--cached-states int8|exact] [--decode-share SHARE]"
      " [--decode-gap MS] [--gpu-share PERCENT]"
      " [--max-image-patches PATCHES] [--max-video-bytes BYTES] [--persistent-cache on|off] [--cache-dir DIRECTORY]"
      " [--max-cache-disk-writes BYTES] [--cache-history-spacing TOKENS]"
      " [--idle-release SECONDS|off] [--idle-sleep prevent|allow] [--ane on|off]"
      " [--activations auto|bf16] [--weights original|auto] [--relaunch-context TOKENS]"
      " [--ple-memory BYTES|auto|off] [--ple-file-cache on|off|auto]"
      " [--expert-memory BYTES|auto|off] [--expert-file-cache on|off] [--sparse-kv-memory BYTES|auto]"
      " [--kv-spill always] [--verify-rows auto|all]"
      " [--max-concurrent-requests REQUESTS]" +
      (metal::hostUsesApple7Or8()
           ? " [--ane-ffn-share SHARE] [--ane-ffn-minimum-rows ROWS] [--ane-calibration again]"
             " [--prefill-mode bounded|full] [--prefill-bound-ms MILLISECONDS]"
             " [--prefill-bound-scope buffer|command] [--contended-prefill-rows ROWS]"
           : ""));
  writeStderrLine("       " + command + " model-check mlx-affine none|safetensors CONFIG [SHARDS] [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " model-check mistral none|safetensors PARAMS SHARDS");
  writeStderrLine("       " + command + " model-check gguf none|gguf CONFIG GGUF_HEADERS [DRAFT_CONFIG]");
  writeStderrLine("       " + command + " vision-check mlx-affine|gguf safetensors|gguf CONFIG ROOT [headers]");
  writeStderrLine("       " + command + " device-check");
  writeStderrLine("       " + command + " families");
  writeStderrLine("       " + command + " video-frames VIDEO_FILE");
}

// Reports the exception in flight on stderr, as every command ends on one,
// and returns its exit status from sysexits(3): EX_USAGE, after the usage,
// for a command line; EX_DATAERR for a model root it cannot serve; EX_IOERR
// for an I/O failure; else EX_SOFTWARE.
int reportFailure(std::string_view executable) {
  try {
    throw;
  } catch (const engine::UsageError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    printUsage(executable);
    return EX_USAGE;
  } catch (const engine::ModelRootError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return EX_DATAERR;
  } catch (const std::system_error &error) {
    writeStderrLine(std::string("error: native runtime I/O failed: ") + error.what());
    return static_cast<int>(engine::NativeProcessExit::IoFailure);
  } catch (const std::exception &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return static_cast<int>(engine::NativeProcessExit::EngineFailure);
  }
}

std::filesystem::path executablePath() {
  uint32_t size = PATH_MAX;
  std::vector<char> buffer(size);
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
    buffer.resize(size);
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
      throw std::runtime_error("could not resolve executable path");
    }
  }
  std::error_code error;
  std::filesystem::path path = std::filesystem::canonical(buffer.data(), error);
  if (error) {
    throw std::runtime_error("could not canonicalize executable path: " +
                             error.message());
  }
  return path;
}

// Splash's caches in the home directory; empty without one.
std::filesystem::path splashCaches() {
  const char *home = std::getenv("HOME");
  return home && *home ? std::filesystem::path(home) / "Library/Caches/Splash"
                       : std::filesystem::path();
}

engine::RuntimeBootstrapConfig
bootstrapConfig(const engine::NativeArguments &arguments) {
  engine::RuntimeBootstrapConfig config;
  config.resources.metallibPath =
      executablePath().parent_path() / "splash.metallib";
  config.resources.modelRoot = arguments.modelRoot;
  config.resources.model = arguments.model;
  config.resources.buildId = SPLASH_BUILD_ID;
  config.resources.maximumMemoryBytes = arguments.maxMemoryBytes;
  config.resources.cacheDisk = arguments.maxCacheDisk;
  config.resources.cacheDiskWritesPerDay = arguments.maxCacheDiskWritesBytes;
  config.resources.cacheHistorySpacingTokens = arguments.cacheHistorySpacingTokens;
  config.resources.persistentCache = arguments.persistentCache;
  config.resources.cacheRoot = arguments.cacheRoot;
  if (const std::filesystem::path caches = splashCaches();
      config.resources.cacheRoot.empty() && !caches.empty())
    config.resources.cacheRoot = caches / "prefix-cache";
  config.resources.kvFormat = arguments.kvFormat;
  config.resources.stateFormat = arguments.stateFormat;
  config.resources.exactCachedStates = arguments.exactCachedStates;
  config.resources.maximumImagePatches = arguments.maxImagePatches;
  config.resources.maximumVideoBytes = arguments.maxVideoBytes;
  config.resources.idleReleaseSeconds = arguments.idleReleaseSeconds;
  config.resources.aneFfn =
      arguments.neuralEngine
          ? engine::AneFfnSetting::fromGiven(arguments.aneFfnShare, arguments.aneFfnMinimumRows)
          : engine::AneFfnSetting{.enabled = false};
  config.resources.aneFfn.recalibrate = arguments.recalibrateAne;
  config.resources.relaunchContext = arguments.relaunchContext;
  config.resources.pleMemory = arguments.pleMemory;
  config.resources.pleFileCache = arguments.pleFileCache;
  config.resources.expertMemory = arguments.expertMemory;
  config.resources.expertFileCache = arguments.expertFileCache;
  config.resources.sparseKvMemory = arguments.sparseKvMemory;
  config.resources.kvSpillAlways = arguments.kvSpillAlways;
  config.resources.verifyRows = arguments.verifyRows;
  config.resources.lanes = arguments.lanes;
  config.resources.splitPeer = arguments.splitPeer;
  // Each state inside a prompt makes a split's head wait for its stage: it
  // keeps those a later prompt resumes from, not the recovery points between.
  if (!arguments.splitPeer.empty()) config.nativeLoop.engine.prefillCheckpointTokens = 0;
  config.resources.int8Activations = arguments.int8Activations;
  config.resources.weights = arguments.weights;
  config.nativeLoop.engine.maxContext = arguments.maxContext;
  config.nativeLoop.engine.scheduling.decodeShare = arguments.decodeShare;
  config.nativeLoop.engine.scheduling.decodeGapMilliseconds = arguments.decodeGapMilliseconds;
  config.nativeLoop.engine.prefillCommandMilliseconds = arguments.prefillCommandMilliseconds;
  config.nativeLoop.engine.prefillBoundPerBuffer = arguments.prefillBoundPerBuffer;
  config.nativeLoop.engine.contendedPrefillRows = arguments.contendedPrefillRows;
  config.nativeLoop.gpuSharePercent = arguments.gpuSharePercent;
  return config;
}

// The time the newest restore points of a persistent cache get to reach the
// disk once the transport has ended, before the cache closes; the server
// waits supervision::kStop for the engine to exit.
constexpr auto kFlushBudget = supervision::kFlush;

// A clean close of a persistent cache, however the transport ended: the
// newest restore points reach the disk, then the cache closes. An engine
// that fails meanwhile writes nothing more, and its cache counts as ending
// uncleanly.
void closePersistentCache(engine::FdTransport &transport,
                          engine::ServingRuntime &runtime) {
  engine::NativeRuntime &loop = runtime.nativeLoop();
  const bool flushed = transport.runFlush(loop, kFlushBudget);
  if (!loop.engineHealthy()) {
    writeStderrLine("error: the engine failed while it saved its newest restore points (" +
                    loop.engineFailure() + ")");
    return;
  }
  if (!flushed)
    logLine("Persistent cache: stopping before every newest restore point reached the disk.");
  if (!runtime.resources().closePersistentCache())
    writeStderrLine("error: the persistent cache did not reach the disk; the next start takes it "
                    "back on probation.");
}

// Ends a start that failed before Ready, as the exception in flight says: the
// report and exit status of any failure (reportFailure), then the failure's
// class in place of the ReadyEvent: Configuration for the command line, Model
// for the model root it names, the bootstrap's (engine::startFailedEvent),
// else Internal. The frame follows the report, so the server's line about it
// follows the report too.
int refuseStart(engine::FdTransport &transport, std::string_view executable) {
  const int exit = reportFailure(executable);
  using Kind = protocol::StartFailureKind;
  protocol::StartFailedEvent failure;
  try {
    throw;
  } catch (const engine::UsageError &error) {
    failure = {.kind = Kind::Configuration, .message = error.what()};
  } catch (const engine::ModelRootError &error) {
    failure = {.kind = Kind::Model, .message = error.what()};
  } catch (const engine::RuntimeBootstrapError &error) {
    failure = engine::startFailedEvent(error.report());
  } catch (const std::exception &error) {
    failure = {.kind = Kind::Internal, .message = error.what()};
  }
  const auto frame = protocol::serializeEvent(failure, protocol::ProtocolLimits{});
  if (!frame)
    return exit;
  try {
    transport.outputSink()(*frame.value);
  } catch (...) {
  }
  return exit;
}

// A resident target's engine as withResident() has it run.
struct ResidentEngine final {
  engine::NativeRuntime &loop;
  engine::MemoryControl &control;
  metal::MetalBackend &backend;
  engine::ResidentModel &target;
};

// Single-sequence targets own their KV extent and state. They share the
// native scheduler, framing, command control and memory admission with
// targets whose external draft and paged state need a full resource plan.
// A split's Mac builds the engine of its blocks alone, a head's joined to its
// stage's. `run` serves with it once Ready is out.
int withResident(engine::RuntimeBootstrapConfig config, const engine::NativeArguments &arguments,
                 engine::NativeRuntime::ByteSink output, const std::function<double()> &maxTickMilliseconds,
                 const std::function<int(const ResidentEngine &)> &run) {
  using namespace engine;
  const ResidentModel::Part part{arguments.splitLo, arguments.splitHi ? arguments.splitHi : ResidentModel::Part::blocks,
                                 arguments.splitLends};
  auto socket = std::make_unique<model::SocketRemote>();
  model::SocketRemote &connection = *socket;
  const auto stage =
      arguments.splitPeer.empty() ? nullptr : std::make_shared<ResidentModel::StageLink>(std::move(socket));
  auto &resources = config.resources;
  auto &core = config.nativeLoop.engine;
  // A stage's start watches no notifications: it reads the system's level.
  if (!resources.memoryPressure)
    resources.memoryPressure = [] { return querySystemMemoryPressure().value_or(MemoryPressure::Normal); };
  const auto context = core.maxContext;
  const auto lanes = resources.lanes;
  core.maxImagePatches = std::filesystem::is_directory(resources.modelRoot / "vision") ? resources.maximumImagePatches : 0;
  core.imagePatchPixels = ResidentModel::imagePatchPixels;
  metal::MetalBackend backend(resources.metallibPath.string(), resources.idleReleaseSeconds);
  const auto &device = backend.capabilities();
  const auto physical = device.physicalMemoryBytes;
  const auto limit = EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes,
                                                         resources.maximumMemoryBytes, physical);
  MemoryGovernor governor(backend, limit, EngineMemoryPolicy::hostAvailableReserveBytes(physical),
                          EngineMemoryPolicy::hostSpareReserveBytes(physical), resources.hostMemory,
                          model::kPipelineReserveBytes + model::kRuntimeOverheadReserveBytes);
  governor.setPressure(resources.memoryPressure());
  auto admit = governor.allocationAdmission();
  std::unique_ptr<ResidentModel> target;
  const bool quantizeTrunk = resources.weights == model::gguf::Float16Weights::Q8_0;
  const bool q8Trunk = quantizeTrunk || ResidentModel::trunkIsQ8(resources.modelRoot / "target");
  const auto draftPath = resources.modelRoot / "draft";
  const std::optional<std::filesystem::path> draftDir =
      std::filesystem::is_directory(draftPath) ? std::optional{draftPath} : std::nullopt;
  const bool externalDraft = draftDir.has_value();
  if (!part.whole() &&
      (externalDraft || std::filesystem::is_regular_file(resources.modelRoot / "target" / "params.json")))
    throw UsageError("this model splits across Macs from a GGUF alone, with its own predictor: leave out --draft-model");
  ResidentModel::ExpertStreaming expertStreaming{};
  const auto lowBit = ResidentModel::lowBitBytes(resources.modelRoot / "target");
  const uint64_t residentBytes =
      !part.whole() ? ResidentModel::partBytes(resources.modelRoot / "target", part, quantizeTrunk, context, lanes,
                                               core.maxImagePatches)
      : lowBit
          ? ResidentModel::nonExpertBytes(context, lanes, q8Trunk, externalDraft, core.maxImagePatches) -
                lowBit->trunkSaved + lowBit->experts
          : ResidentModel::requiredBytes(context, lanes, q8Trunk, 0, externalDraft, core.maxImagePatches);
  const uint64_t minExperts = ResidentModel::minimumExpertMemoryBytes();
  const uint64_t allExperts = ResidentModel::totalExpertMemoryBytes();
  const uint64_t charged = governor.snapshot().chargedBytes;
  const uint64_t budget = limit > charged ? limit - charged : 0;
  switch (resources.expertMemory.mode) {
    case StreamedSetting::Mode::Off:
      break;
    case StreamedSetting::Mode::Size:
    case StreamedSetting::Mode::Loaded:
      if (!part.whole()) throw UsageError("--expert-memory cannot stream a split's experts: use --expert-memory off");
      if (lowBit)
        throw UsageError("--expert-memory cannot stream low-bit experts: use --expert-memory off");
      if (resources.expertMemory.bytes < minExperts)
        throw UsageError("--expert-memory needs at least " + std::to_string((minExperts + (1ULL << 20) - 1) >> 20) +
                         " MiB for " + std::string(ResidentModel::family));
      if (resources.expertMemory.bytes < allExperts)
        expertStreaming = {.memoryBytes = resources.expertMemory.bytes,
                           .floorBytes = resources.expertMemory.bytes,
                           .fileCache = resources.expertFileCache};
      break;
    case StreamedSetting::Mode::Auto:
      if (residentBytes > budget && !lowBit && part.whole()) {
        const uint64_t nonExpert =
            ResidentModel::nonExpertBytes(context, lanes, q8Trunk, externalDraft, core.maxImagePatches, true);
        if (budget < nonExpert + minExperts)
          throw UsageError("resident target needs at least " + std::to_string((nonExpert + minExperts) >> 20) +
                           " MiB with streamed experts (budget " + std::to_string(budget >> 20) + " MiB)");
        expertStreaming = {.memoryBytes = std::min(budget - nonExpert, allExperts),
                           .floorBytes = 0,
                           .fileCache = resources.expertFileCache};
      }
      break;
  }
  const ClaimId claim = governor.ledger().open({.cls = ClaimClass::Floor});
  {
    MemoryGovernor::Scope start(governor, claim);
    const uint64_t startupExpertBytes =
        expertStreaming.memoryBytes
            ? (expertStreaming.floorBytes
                   ? expertStreaming.floorBytes
                   : std::clamp(static_cast<uint64_t>(double(expertStreaming.memoryBytes) * model::kExpertFloorShare),
                                minExperts, expertStreaming.memoryBytes))
            : 0;
    const auto bytes =
        lowBit || !part.whole() ? residentBytes
               : ResidentModel::requiredBytes(context, lanes, q8Trunk, startupExpertBytes, externalDraft,
                                              core.maxImagePatches);
    const auto result = admit(bytes, [&] {
      target = std::make_unique<ResidentModel>(backend, resources.modelRoot / "target", context, core.maxImagePatches,
                                               lanes, quantizeTrunk, expertStreaming, draftDir, admit, part, stage);
    });
    if (!result)
      throw UsageError("resident target needs " + std::to_string(bytes >> 20) + " MiB: " +
                       metal::allocationFailureName(result.failure));
  }
  governor.ledger().close(claim);
  for (model::ElasticPool *elastic : target->pools()) governor.ledger().addPool(*elastic);
  KvPool pool(*target, target->pageCount());
  Cache cache(pool, nullptr, {});
  class ResidentKvMemory final : public model::WeightMemory {
  public:
    ResidentKvMemory(KvPool &pool, Cache &cache) noexcept : pool_(pool), cache_(cache) {}

    [[nodiscard]] bool released() const noexcept override {
      return pool_.allocatedExtents(kv::PageForm::Full) == 0;
    }

    void release() override {
      cache_.setWantedChains({});
      const uint64_t targetBytes = pool_.allocatedBytes();
      if (!targetBytes) return;
      VictimQuery query;
      query.need.bytes = targetBytes;
      query.lackingBytes = targetBytes;
      query.rights.units = true;
      query.rights.inUse = true;
      query.rights.certainReuse = TakeRights::CertainReuse::All;
      query.rights.reserves = TakeRights::Reserves::NextExtent;
      while (const auto victim = cache_.peek(query, nullptr)) {
        if (!cache_.take(query, *victim).gave()) break;
      }
      static_cast<void>(cache_.releaseEmptyExtents(false));
    }

    [[nodiscard]] bool restore(const metal::AllocationAdmission &) override {
      const metal::AllocationResult restored = pool_.fillRunway(kv::PageForm::Full);
      if (!restored)
        throw metal::MetalAllocationError(
            "unable to restore KV history: " + std::string(metal::allocationFailureName(restored.failure)),
            restored.failure);
      return true;
    }

  private:
    KvPool &pool_;
    Cache &cache_;
  };
  ResidentKvMemory kvMemory(pool, cache);
  target->setKvMemory(&kvMemory);
  struct KvMemoryGuard final {
    ResidentModel &target;
    ~KvMemoryGuard() { target.setKvMemory(nullptr); }
  } kvMemoryGuard{*target};
  core.prefillCheckpointTokens = 0;
  core.vocabularySize = ResidentModel::vocabulary;
  core.weights = WeightResidencyConfig{&target->weightMemory(), admit, resources.idleReleaseSeconds * 1000};
  connectToGovernor(core, governor);
  protocol::ProtocolLimits limits;
  limits.imagePatchPixels = core.imagePatchPixels;
  limits.imageRowSeparators = ResidentModel::imageRowSeparators;
  limits.maxPromptTokens = limits.maxLogicalOutputTokens = context;
  NativeRuntime loop(config.nativeLoop, cache, *target, std::move(output), limits);
  MemoryControl control(governor, backend, loop);
  loop.serveStatus([&] {
    const bool healthy = backend.healthy();
    return runtimeStatusJson({.engine = loop.statusSnapshot(),
                              .resourceWait = loop.resourceWaitSnapshot(),
                              .weights = loop.weightsSnapshot(),
                              .metrics = loop.metricsSnapshot(),
                              .telemetry = target->telemetry(),
                              .metalMemory = backend.memoryStats(),
                              .metalHealthy = healthy,
                              .metalFailureReason = healthy ? std::string{} : backend.unhealthyReason(),
                              .pipelinesCreatedWhileServing = backend.pipelinesCreatedWhileServing(),
                              .memoryGovernor = governor.snapshot(),
                              .thermalState = queryThermalState(),
                              .loopMaxTickMilliseconds = maxTickMilliseconds(),
                              .streamedExperts = target->expertStoreStats()}, nullptr, lanes);
  });
  target->preparePipelines();
  governor.growToTargets(loop.monotonicMilliseconds(), resources.memoryPressure());
  // The stage answers once its own engine has started.
  if (stage) {
    const std::string identity = ResidentModel::identity(resources.modelRoot / "target");
    const size_t colon = arguments.splitPeer.rfind(':');
    std::string why = connection.open(arguments.splitPeer.substr(0, colon), arguments.splitPeer.substr(colon + 1),
                                      {.model = identity, .layers = {part.end, ResidentModel::Part::blocks},
                                       .share = part.lends, .lanes = lanes, .imagePatches = core.maxImagePatches});
    const bool other = !why.empty() && connection.refused();
    if (why.empty() && connection.pages() < target->pageCount())
      why = "the stage has the K/V of a shorter context (pass both Macs the same --max-context)";
    const int rows = connection.takeShareConnection();
    if (why.empty() && part.lends && rows < 0) why = "no second connection to the stage";
    if (rows >= 0) target->target().setShareConnection(rows);
    if (!why.empty())
      throw RuntimeBootstrapError(RuntimeBootstrapReport{
          .resourceFailure = other || connection.pages() ? RuntimeResourceFailure::Other : RuntimeResourceFailure::Stage,
          .message = "split: " + why});
  }
  target->warmUp();
  backend.beginServing();
  loop.announceReady({.maxConcurrentRequests = lanes, .maxContextTokens = context, .vision = core.maxImagePatches != 0,
                      .vocabularySize = core.vocabularySize, .stopTokens = {2}, .maskRows = 1});
  const int exit = run({loop, control, backend, *target});
  if (!loop.engineHealthy()) writeStderrLine("error: " + loop.engineFailure());
  if (!backend.healthy()) _exit(exit);
  backend.stop();
  return exit;
}

// serve-native. Its transport is the server's pipes, open before the command
// line is read, so that every start that fails before Ready tells the server
// why (refuseStart), and a start whose server has gone stops: the input's end
// before run() requests a shutdown (FdTransport).
int serveNative(int argc, char **argv) {
  if (const std::filesystem::path caches = splashCaches(); !caches.empty())
    reportLegacyWeightCache(caches / "weights");
  engine::FdTransport transport(STDIN_FILENO, STDOUT_FILENO);
  engine::StopSignals signals(transport);
  std::optional<MemoryPressureMonitor> pressureMonitor;
  IdleSleepAssertion idleSleep;

  std::unique_ptr<engine::ServingRuntime> runtime;
  try {
    const engine::NativeArguments arguments = engine::parseNativeArguments(argc, argv, metal::hostUsesApple7Or8());
    pressureMonitor.emplace(transport.controlNotifier());
    engine::StartupRetryWindow recovery(supervision::kStartRetryWindow);
    bool reportedRecoveryWait = false;
    while (!runtime) {
      if (transport.shutdownRequested())
        return static_cast<int>(engine::NativeProcessExit::CleanEof);
      engine::RuntimeBootstrapConfig config = bootstrapConfig(arguments);
      config.resources.memoryPressure = [&] { return pressureMonitor->pressure(); };
      config.resources.cancelled = [&] { return transport.shutdownRequested(); };
      if (arguments.preventIdleSleep)
        config.nativeLoop.holdingRequests = [&](bool held) { idleSleep.hold(held); };
      if (arguments.residentTarget) {
        const auto pressure = config.resources.memoryPressure;
        return withResident(std::move(config), arguments, transport.outputSink(),
                            [&] { return transport.maxTickMilliseconds(); }, [&](const ResidentEngine &engine) {
                              transport.setControlHandler([&] { return engine.control.run(pressure()); });
                              return static_cast<int>(transport.run(engine.loop));
                            });
      }
      try {
        runtime = engine::ServingRuntime::start(std::move(config), transport.outputSink(),
                                                [&transport] { return transport.maxTickMilliseconds(); });
      } catch (const engine::RuntimeBootstrapError &error) {
        if (transport.shutdownRequested())
          return static_cast<int>(engine::NativeProcessExit::CleanEof);
        const auto now = AwakeClock::now();
        const auto recoveryDeadline = recovery.retryUntil(error.report(), now);
        if (!recoveryDeadline)
          throw;
        if (!reportedRecoveryWait) {
          logLine("Waiting for sufficient available memory to start; "
                  "the macOS reserve remains protected...");
          reportedRecoveryWait = true;
        }
        const auto resumeAt =
            std::min(now + engine::kStartupMemoryRecoveryPoll, *recoveryDeadline);
        while (AwakeClock::now() < resumeAt &&
               !transport.shutdownRequested()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
      }
    }
  } catch (const std::exception &) {
    return refuseStart(transport, argv[0]);
  }
  // Ready follows the start, out of refuseStart's reach: the server takes a
  // StartFailed after Ready for a protocol failure, so a failure from Ready
  // on ends the process with its report alone.
  try {
    runtime->announceReady();
  } catch (const std::exception &) {
    // A stop requested meanwhile ends the process as a stop: it cuts the
    // Ready write short (FdTransport::writeAll), which is no failure.
    if (transport.shutdownRequested())
      return static_cast<int>(engine::NativeProcessExit::CleanEof);
    throw;
  }

  transport.setControlHandler([&pressureMonitor, &runtime] {
    return runtime->controlPass(pressureMonitor->pressure());
  });
  const auto exit = transport.run(runtime->nativeLoop());
  switch (exit) {
  case engine::NativeProcessExit::CleanEof:
    break;
  case engine::NativeProcessExit::ProtocolFailure:
    writeStderrLine(
        "error: native transport stopped after a protocol failure");
    break;
  case engine::NativeProcessExit::EngineFailure:
    writeStderrLine(
        "error: native transport stopped after an engine failure (" +
        (transport.failure().empty() ? runtime->nativeLoop().engineFailure()
                                     : transport.failure()) +
        ")");
    // A command the backend gave up on may never complete; teardown would
    // wait for it. The OS and the driver reclaim everything, as after
    // SIGKILL.
    if (!runtime->resources().backend().healthy()) {
      writeStderrLine(
          "error: the Metal backend is unhealthy; exiting without teardown");
      _exit(static_cast<int>(exit));
    }
    break;
  case engine::NativeProcessExit::IoFailure:
    writeStderrLine(
        "error: native transport stopped after an I/O failure (" +
        transport.failure() + ")");
    break;
  }
  // Not only after CleanEof: a protocol or I/O failure leaves the engine
  // healthy, and its newest restore points still reach the disk.
  if (runtime->resources().cache().persistent() && runtime->nativeLoop().engineHealthy())
    closePersistentCache(transport, *runtime);
  return static_cast<int>(exit);
}

// The engine's device rule, which the launcher runs before any download:
// serve-native applies it only once the model is prepared.
int checkDevice(int argc) {
  if (argc != 2)
    throw engine::UsageError("device-check takes no arguments");
  const auto message = metal::probeDeviceCapabilities().validationMessage();
  if (!message)
    return 0;
  writeStderrLine("error: " + *message);
  return static_cast<int>(engine::NativeProcessExit::EngineFailure);
}

// The engine's rules for an upstream model's configuration, which the
// installer applies before any weight download: the family it describes, as
// JSON, or the refusal (model::inspectSourceConfiguration).
int checkModel(int argc, char **argv) {
  // The draft's config, when given, follows the target's: its config, and
  // the directory of its headers after it, which a GGUF always has.
  const bool headers = argc > 2 && (std::string_view(argv[2]) == "gguf" ||
                                    (argc > 5 && std::filesystem::is_directory(argv[5])));
  const int draftIndex = headers ? 6 : 5;
  if (argc != draftIndex && argc != draftIndex + 1)
    throw engine::UsageError(
        "model-check takes the source formats, the target's config, the target's headers and the draft's config");
  const auto path = [&](int index) {
    return index < argc ? std::optional<std::filesystem::path>(argv[index]) : std::nullopt;
  };
  std::optional<model::gguf::WeightModes> weights;
  const std::string_view family = model::inspectSourceConfiguration(
      argv[2], argv[3], argv[4], draftIndex == 6 ? path(5) : std::nullopt, path(draftIndex), &weights);
  // vision_prefixes: the prefixes a safetensors checkpoint gives a vision
  // tower's tensors, which no target's tensor has, and by which the
  // installer tells the tower's shards from the target's
  // (model::visionTensorPrefixes); quantizable_weights: whether
  // --weights auto loads any weight of the target in another format;
  // weight_bytes: the bytes its weights load into under either;
  // memory_budget_bytes: the most this Mac's GPU holds of a start without
  // --max-memory, weights and all (the engine's automatic budget); these
  // three absent where its headers were not given.
  json::Writer w;
  w.object([&] {
    w.field("family", family);
    w.array("vision_prefixes", [&] {
      for (const std::string_view prefix : model::visionTensorPrefixes()) w.value(prefix);
    });
    if (weights) {
      w.field("quantizable_weights", weights->differ);
      w.key("weight_bytes");
      w.object([&] {
        w.field("original", weights->originalBytes);
        w.field("auto", weights->autoBytes);
      });
      const DeviceCapabilities device = metal::probeDeviceCapabilities();
      w.field("memory_budget_bytes", engine::EngineMemoryPolicy::hardBudgetBytes(
                                         device.recommendedMaxWorkingSetBytes, 0, device.physicalMemoryBytes));
    }
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

// The tower of an upstream model's configuration checked from ROOT's
// vision/, which the installer links the tower's files into: bound to their
// headers alone, which it copies before any download, with `headers`
// after ROOT; else prepared once from the downloaded files. Nothing but its
// status, or the refusal (model::checkVisionSource).
int checkVision(int argc, char **argv) {
  const bool headers = argc == 7 && std::string_view(argv[6]) == "headers";
  if (argc != 6 && !headers)
    throw engine::UsageError("vision-check takes the source formats, the target's config, the tower's root and, "
                             "for its headers alone, headers");
  model::checkVisionSource(argv[2], argv[3], argv[4], argv[5],
                           headers ? model::SourceContents::Headers : model::SourceContents::Files);
  return 0;
}

// What each family's layout gives the options a start takes
// (model::familyFacts), as JSON by family, which the installer reports to the
// app (install/families.py).
int printFamilies(int argc) {
  if (argc != 2)
    throw engine::UsageError("families takes no arguments");
  json::Writer w;
  w.object([&] {
    for (const model::FamilyFacts &facts : model::familyFacts())
      w.object(json::Key(facts.family), [&] {
        w.field("experts", facts.experts)
            .field("recurrent_state", facts.recurrentState)
            .field("ple_table", facts.pleTable)
            .field("sparse_kv", facts.sparseKv)
            .field("dense_ffn", facts.denseFfn)
            .field("context_tokens", facts.contextTokens)
            .field("max_context_tokens", facts.maximumContextTokens)
            .field("activations", facts.activations)
            .array("kv_formats", [&] {
              for (const kv::FormatFacts &format : kv::kFormatFacts)
                if (facts.kvFormats & kv::formatBit(format.format)) w.value(format.name);
            });
      });
  });
  std::printf("%s\n", w.str().c_str());
  return 0;
}

// A stage's loop: serves the heads that connect on `listener`, each by `serve`,
// until the server ends its input.
int serveHeads(int listener, engine::NativeRuntime &loop, metal::MetalBackend &backend, bool preventIdleSleep,
               const std::function<void(int, std::mutex &)> &serve) {
  // One head at a time, each served on a thread of its own until it leaves,
  // while this one answers the server's status probes between its passes
  // (`turn`) and ends with the server's end of the input. The engine holds no
  // requests of its own: receive() handles status and release frames alone.
  std::mutex turn;
  std::atomic<bool> serving{false};
  std::thread head;
  int fd = -1;
  const auto endHead = [&] {
    if (fd < 0) return;
    // The pass loop waits on the head's next message: end the connection first.
    ::shutdown(fd, SHUT_RDWR);
    head.join();
    ::close(std::exchange(fd, -1));
  };
  // A head waits for this Mac at any moment: it stays awake for one.
  IdleSleepAssertion awake;
  while (!loop.connectionMustClose()) {
    // Its GPU does not come back: the server starts the engine again. Teardown
    // would wait for a command that may never end (serveNative).
    if (!backend.healthy()) {
      // The head hears why from the pass that failed, and leaves.
      for (int wait = 0; serving && wait < 40; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(50));
      writeStderrLine("error: the stage's Metal backend is unhealthy; exiting without teardown");
      _exit(static_cast<int>(engine::NativeProcessExit::EngineFailure));
    }
    if (fd >= 0 && !serving) endHead();
    awake.hold(fd >= 0 && preventIdleSleep);
    pollfd waits[]{{STDIN_FILENO, POLLIN, 0}, {fd < 0 ? listener : -1, POLLIN, 0}};
    if (::poll(waits, 2, 50) <= 0) continue;
    if (waits[0].revents) {
      std::array<uint8_t, 65536> bytes{};
      const ssize_t count = ::read(STDIN_FILENO, bytes.data(), bytes.size());
      if (count < 0 && errno == EINTR) continue;
      const std::lock_guard lock(turn);
      if (count <= 0) {
        static_cast<void>(loop.finishInput());
        break;
      }
      static_cast<void>(loop.receive(std::span<const uint8_t>(bytes.data(), size_t(count))));
    }
    if (waits[1].revents) {
      fd = ::accept(listener, nullptr, nullptr);
      if (fd < 0) continue;
      serving = true;
      head = std::thread([&serve, &turn, &serving, fd] {
        try {
          serve(fd, turn);
        } catch (const std::exception &error) {
          logWarning("The split's head was dropped: ", error.what());
        }
        serving = false;
      });
    }
  }
  endHead();
  ::close(listener);
  return 0;
}

// A stage of a layer split (docs/server.md):
// stage-native MODEL_DIRECTORY MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto HOST:PORT
// [MAX_CACHE_DISK_BYTES] [native options], its own address last (where its head
// reaches it). It starts the engine of its run of layers, listens for its
// head, and serves the head's passes (model::RuntimeModel::serveStage), which
// answer each with the rows' state after its layers.
int serveStage(int argc, char **argv) {
  if (argc < 6)
    throw engine::UsageError("stage-native requires MODEL_DIRECTORY, MAX_CONTEXT, MAX_MEMORY_BYTES and its own HOST:PORT");
  // Its own address is the last argument; the rest is serve-native's.
  const std::string mine = argv[argc - 1];
  std::vector<const char *> forwarded(argv, argv + argc - 1);
  const engine::NativeArguments arguments =
      engine::parseNativeArguments(int(forwarded.size()), forwarded.data(), metal::hostUsesApple7Or8());

  const size_t colon = mine.rfind(':');
  if (colon == std::string::npos || colon == 0)
    throw engine::UsageError("the stage's address must be HOST:PORT");
  const std::string host = mine.substr(0, colon), port = mine.substr(colon + 1);
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  addrinfo *found = nullptr;
  if (const int err = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &found); err != 0)
    throw engine::UsageError(std::string("cannot resolve the stage's address ") + host + ": " + ::gai_strerror(err));
  int listener = -1;
  std::string why = "no address for " + host;
  for (addrinfo *ai = found; ai != nullptr && listener < 0; ai = ai->ai_next) {
    const int candidate = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (candidate < 0) continue;
    const int one = 1;
    ::setsockopt(candidate, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (::bind(candidate, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(candidate, 8) == 0) {
      listener = candidate;
    } else {
      why = "cannot listen on " + mine + " (" + std::strerror(errno) + ")";
      ::close(candidate);
    }
  }
  ::freeaddrinfo(found);
  if (listener < 0) throw engine::UsageError(why);

  // A head that leaves while its answer is written ends its session alone.
  ::signal(SIGPIPE, SIG_IGN);
  engine::RuntimeBootstrapConfig config = bootstrapConfig(arguments);
  // The stage's Python server waits for Ready as any engine's does and probes
  // /status on stdin. The stage's own listener is on the head's port, so this
  // transport is only the control channel: it writes Ready and status frames
  // to stdout, while main reads stdin directly between the head's passes.
  auto output = [](std::span<const uint8_t> bytes) {
    size_t at = 0;
    while (at < bytes.size()) {
      const ssize_t written = ::write(STDOUT_FILENO, bytes.data() + at, bytes.size() - at);
      if (written > 0) {
        at += size_t(written);
        continue;
      }
      if (written < 0 && errno == EINTR) continue;
      break;
    }
  };
  const auto ticks = [] { return 100.0; };
  if (arguments.residentTarget)
    return withResident(std::move(config), arguments, output, ticks, [&](const ResidentEngine &engine) {
      const std::string identity = engine::ResidentModel::identity(arguments.modelRoot / "target");
      return serveHeads(listener, engine.loop, engine.backend, arguments.preventIdleSleep,
                        [&](int fd, std::mutex &turn) { engine.target.serveStage(identity, fd, turn); });
    });
  auto runtime = engine::ServingRuntime::start(std::move(config), output, ticks);
  runtime->announceReady();
  // A stage's passes allocate KV extents after Ready (Runtime::stagePass),
  // so serving needs an open memory claim; the startup claim's scope ended
  // when Ready was announced. Keep one claim for the stage's whole life.
  auto &governor = runtime->resources().memoryGovernor();
  const auto claim = governor.ledger().open({.cls = engine::ClaimClass::InService});
  engine::MemoryGovernor::Scope servingScope(governor, claim);
  return serveHeads(listener, runtime->nativeLoop(), runtime->resources().backend(), arguments.preventIdleSleep,
                    [&](int fd, std::mutex &turn) { runtime->modelRuntime().serveStage(fd, turn); });
}

// The frame indices of `line`, separated by spaces, as video-frames reads
// them: ascending, a frame repeated as wanted, each below the video's
// `frames`.
std::vector<uint64_t> frameIndices(std::string_view line, uint64_t frames) {
  std::vector<uint64_t> indices;
  for (const char *at = line.data(), *end = at + line.size(); at < end;) {
    if (*at == ' ') {
      ++at;
      continue;
    }
    uint64_t index = 0;
    const auto [stop, error] = std::from_chars(at, end, index);
    if (error != std::errc() || index >= frames || (!indices.empty() && index < indices.back()))
      throw engine::UsageError("video-frames reads ascending frame indices below the video's frame count");
    indices.push_back(index);
    at = stop;
  }
  return indices;
}

// The frames of a video file a client sent, which the server runs sandboxed
// (server/video_worker.py), as it samples them: first one JSON line of the
// video's frame count and rate (video::probe), then, for the frame indices
// the line on stdin names (frameIndices), each frame (video::decode) as its
// upright width and height (two little-endian uint32) and its RGB rows; the
// server times a frame by its index, as the reference does. Everything goes
// through stdout's stream, flushed after the line and after each frame,
// which the server reads as it comes. A file it cannot take as a video ends
// it with EX_DATAERR and the reason on stderr.
int videoFrames(int argc, char **argv) {
  if (argc != 3)
    throw engine::UsageError("video-frames takes a video file");
  const std::filesystem::path path(argv[2]);
  try {
    const video::Track track = video::probe(path);
    json::Writer w;
    w.object([&] {
      w.field("frames", track.frames);
      w.key("fps").exact(track.fps);
    });
    std::printf("%s\n", w.str().c_str());
    if (std::fflush(stdout) != 0)
      throw std::system_error(errno, std::generic_category(), "cannot write the video's track");
    std::string line;
    std::getline(std::cin, line);
    const std::vector<uint64_t> indices = frameIndices(line, track.frames);
    video::decode(path, indices, [](const video::Frame &frame) {
      const uint32_t sides[2] = {frame.width, frame.height};
      if (std::fwrite(sides, sizeof sides, 1, stdout) != 1 ||
          std::fwrite(frame.rgb.data(), 1, frame.rgb.size(), stdout) != frame.rgb.size() || std::fflush(stdout) != 0)
        throw std::system_error(errno, std::generic_category(), "cannot write a video frame");
    });
    return 0;
  } catch (const video::VideoError &error) {
    writeStderrLine(std::string("error: ") + error.what());
    return EX_DATAERR;
  }
}

} // namespace
} // namespace splash

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      const std::string_view command = argc > 1 ? argv[1] : "";
      if (command == "device-check")
        return splash::checkDevice(argc);
      if (command == "model-check")
        return splash::checkModel(argc, argv);
      if (command == "vision-check")
        return splash::checkVision(argc, argv);
      if (command == "families")
        return splash::printFamilies(argc);
      if (command == "serve-native")
        return splash::serveNative(argc, argv);
      if (command == "stage-native")
        return splash::serveStage(argc, argv);
      if (command == "video-frames")
        return splash::videoFrames(argc, argv);
      throw splash::engine::UsageError(command.empty() ? std::string("expected a command")
                                                       : "unknown command " + std::string(command));
    } catch (const std::exception &) {
      return splash::reportFailure(argc > 0 ? argv[0] : "splash");
    }
  }
}
