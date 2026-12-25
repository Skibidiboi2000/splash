#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentExperts.h"
#include "metal/abi/QuantFormat.h"
#include "ops/DeltaProduct.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/Linear.hpp"

#include <functional>
#include <memory>
#include <span>

namespace splash::ops {

struct AttentionLane final {
  uint32_t rowOffset = 0;
  uint32_t rows = 0;
  uint32_t position = 0;
  metal::MetalBuffer pages;
};

struct TextMatrix final {
  metal::MetalBuffer values;
  uint32_t outputs, inputs;
  // Optional symmetric block-32 Q8_0 scales [outputs, inputs/32]; when
  // set, `values` stores int8 codes [outputs, inputs] instead of BF16 weights.
  // Scales are BF16 by default, or native GGML FP16 when `fp16Scales` is set.
  metal::MetalBuffer scales{};
  bool fp16Scales = false;
  // Weights kept in GGUF formats' planes, which run on ops::Linear (project); `values` and `scales` are then empty.
  std::shared_ptr<const Projection> planes{};
  [[nodiscard]] bool isQ8() const noexcept { return static_cast<bool>(scales); }
};

struct DraftHeadMatrix final {
  metal::MetalBuffer codes, scales;
  uint32_t outputs, inputs;
};

struct ProxyDraftHead final {
  metal::MetalBuffer codes, scales, dv2v;
  uint32_t capacityRows = 0;
  uint32_t activeRows = 0;
};

struct WideReader final {
  metal::MetalBuffer read, norm;
};

struct WideWriter final {
  metal::MetalBuffer write, retention;
};

// One matrix of a layer's routed experts, every expert's: MXFP4 codes and
// exponents, or the planes of a GGUF grid format (metal/abi/QuantFormat.h),
// plane0 in `codes`, the meta plane in `scales` and plane1, where the format
// has one, in `plane1`. The two matrices of a layer may differ in format.
struct ExpertMatrix final {
  metal::MetalBuffer codes, scales;
  metal::MetalBuffer plane1{};
  uint32_t format = GGUF_FMT_MXFP4;
  [[nodiscard]] bool isGguf() const noexcept { return format != GGUF_FMT_MXFP4; }
};

// Whether kernels/shared/latent_gguf.metal runs experts of `format`.
[[nodiscard]] constexpr bool latentGgufFormat(uint32_t format) noexcept {
  return format == GGUF_FMT_IQ1M || format == GGUF_FMT_IQ2XXS || format == GGUF_FMT_IQ2XS ||
         format == GGUF_FMT_IQ2S || format == GGUF_FMT_IQ3XXS || format == GGUF_FMT_IQ3S;
}

// Streamed MXFP4 routed expert store interface (implemented by
// model::LatentExpertStore). Keeps runtime/ops free of model dependencies.
class LatentExpertStream {
public:
  virtual ~LatentExpertStream() = default;
  virtual void addLoad(metal::CommandGraph &graph, uint32_t layer, uint32_t rows, bool isPrefill,
                       const metal::MetalBuffer &routes, const metal::MetalBuffer &tileDescs,
                       const std::function<void()> &beside = {}, bool groupContinue = false,
                       uint32_t groupRows = 0) const = 0;
  [[nodiscard]] virtual metal::MetalBuffer slotTable(uint32_t layer) const = 0;
  [[nodiscard]] virtual std::shared_ptr<const std::vector<metal::MetalBuffer>> liveChunks() const = 0;
};

struct LatentWeights final {
  TextMatrix gate, down, up;
  metal::MetalBuffer bias, norm;
  ExpertMatrix expand, contract;
  TextMatrix gateDown{};
  const LatentExpertStream *stream = nullptr;
  uint32_t streamLayer = 0;
};

struct SparseWeights final {
  TextMatrix q, k, v, out;
  TextMatrix indexQ, indexK, heads;
  metal::MetalBuffer normQ, biasQ, normK, biasK;
  TextMatrix kvIndexK{}, qHeads{};
};

struct PredictionWeights final {
  metal::MetalBuffer normE, normH;
  TextMatrix projection;
  metal::MetalBuffer attentionNorm, shortcutNorm, ffnNorm, outputNorm;
  SparseWeights attention;
  TextMatrix up, down;
  LatentWeights routed;
};

enum class SparsePass { Target, Prediction, PredictionCache };

enum class TextEpilogue { None, Relu2, Add };

struct SparseHistory final {
  metal::MetalBuffer keys, keyScales;
  metal::MetalBuffer values, valueScales;
  metal::MetalBuffer index, indexScales;
};

// Scratch belongs to one command at a time. Each layer consumes the preceding
// layer's residuals in place. The routed path's input survives the mixer.
class HybridText final {
public:
  HybridText(metal::MetalBackend &backend, uint32_t rows, uint32_t context);
  [[nodiscard]] std::span<const metal::MetalBuffer> scratchBuffers() const noexcept { return scratch_; }
  void initializeConstants() const noexcept;
  // Allocates the scratch ops::Linear needs for `matrices`, those with planes, before scratchBuffers() is read.
  void reservePlanes(std::span<const TextMatrix *const> matrices);
  // The rows of storage a projection of up to `rows` rows of a head in planes reaches; `rows` for another.
  [[nodiscard]] uint32_t headStorageRows(const TextMatrix &head, uint32_t rows) const;
  void embed(metal::CommandGraph &graph, const metal::MetalBuffer &tokens, const metal::MetalBuffer &table,
             uint32_t rows) const;
  void embed(metal::CommandGraph &graph, const metal::MetalBuffer &tokens, const TextMatrix &table,
             uint32_t rows) const;
  void embedRowsQ8(metal::CommandGraph &graph, const metal::MetalBuffer &tokens, const TextMatrix &table,
                   const metal::MetalBuffer &out, uint32_t rows) const;
  void read(metal::CommandGraph &graph, const WideReader &reader, const metal::MetalBuffer &out, uint32_t rows) const;
  void readPair(metal::CommandGraph &graph, const WideReader &readerA, const metal::MetalBuffer &outA,
                const WideReader &readerB, const metal::MetalBuffer &outB, uint32_t rows) const;
  void write(metal::CommandGraph &graph, const WideWriter &writer, uint32_t rows) const;
  void writeRead(metal::CommandGraph &graph, const WideWriter &writer, const WideReader &reader,
                 const metal::MetalBuffer &out, uint32_t rows) const;
  void writeReadPair(metal::CommandGraph &graph, const WideWriter &writer, const WideReader &readerA,
                     const metal::MetalBuffer &outA, const WideReader &readerB, const metal::MetalBuffer &outB,
                     uint32_t rows) const;
  void project(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
               const metal::MetalBuffer &out, uint32_t rows, bool floatOutput = false,
               TextEpilogue epilogue = TextEpilogue::None) const;
  void projectSplitF32Bf16(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                           const metal::MetalBuffer &outF32, const metal::MetalBuffer &outBf16, uint32_t out0,
                           uint32_t out1, uint32_t rows) const;
  void projectSplit2(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &out0Buf, const metal::MetalBuffer &out1Buf, uint32_t out0,
                     uint32_t out1, uint32_t rows) const;
  void projectSplit3(metal::CommandGraph &graph, const TextMatrix &matrix, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &out0Buf, const metal::MetalBuffer &out1Buf,
                     const metal::MetalBuffer &out2Buf, uint32_t out0, uint32_t out1, uint32_t out2,
                     uint32_t rows) const;
  void dense(metal::CommandGraph &graph, const TextMatrix &up, const TextMatrix &down, uint32_t rows) const;
  // Routes the rows of `from`, or `shortcut` where none is given.
  void routedPrepare(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows,
                     const metal::MetalBuffer &from = {}) const;
  // The experts' sum goes into `alone` where given, else onto the shared FFN's in `update`.
  void routedExecute(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows,
                     const metal::MetalBuffer &alone = {}) const;
  // Adds rows of an experts' sum to `update`, as routedExecute() does its own.
  void addRouted(metal::CommandGraph &graph, const metal::MetalBuffer &sum, uint32_t rows) const;
  void routed(metal::CommandGraph &graph, const LatentWeights &weights, uint32_t rows, bool isPrefill = false) const;
  // One matrix of the routed experts in a GGUF format: `in` holds a token's
  // latent row (expand) or a route's hidden row (contract), `out` a row a route.
  void ggufExperts(metal::CommandGraph &graph, const ExpertMatrix &matrix, bool expand, const metal::MetalBuffer &in,
                   const metal::MetalBuffer &routes, const metal::MetalBuffer &grouped,
                   const metal::MetalBuffer &tileDescs, const metal::MetalBuffer &out, uint32_t rows) const;
  // The rows from which GGUF experts run the matrix tile, and a tile's most routes there.
  static constexpr uint32_t kGgufBatchRows = 128, kGgufBatchTileRows = 32, kGgufTileRows = 4;
  [[nodiscard]] const metal::MetalBuffer &routesBuffer() const noexcept { return routes_; }
  [[nodiscard]] const metal::MetalBuffer &tileDescsBuffer() const noexcept { return tileDescs_; }
  void attention(metal::CommandGraph &graph, const SparseWeights &weights, const SparseHistory &cache,
                 uint32_t offset, uint32_t rows, SparsePass pass = SparsePass::Target) const;
  void attention(metal::CommandGraph &graph, const SparseWeights &weights, const SparseHistory &cache,
                 std::span<const AttentionLane> lanes, SparsePass pass = SparsePass::Target) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const metal::MetalBuffer &embedding, const metal::MetalBuffer &hidden,
               uint32_t offset, uint32_t rows, bool cacheOnly) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const metal::MetalBuffer &embedding, const metal::MetalBuffer &hidden,
               std::span<const AttentionLane> lanes, bool cacheOnly) const;
  void predict(metal::CommandGraph &graph, const PredictionWeights &weights, const SparseHistory &cache,
               const metal::MetalBuffer &ids, const TextMatrix &embedding, const metal::MetalBuffer &hidden,
               std::span<const AttentionLane> lanes, bool cacheOnly) const;
  void propose(metal::CommandGraph &graph, const DraftHeadMatrix &head, const metal::MetalBuffer &id,
               uint32_t allowMask = TEXT_ALLOW_ALL, float invTemperature = 0.0f, uint64_t seed = 0,
               const metal::MetalBuffer &draftLogits = {}) const;
  void proposeBatch(metal::CommandGraph &graph, const DraftHeadMatrix &head, const metal::MetalBuffer &idsOut,
                    const metal::MetalBuffer &rowParams, uint32_t rows,
                    const metal::MetalBuffer &draftLogits = {}) const;
  void packProxyRows(metal::CommandGraph &graph, const TextMatrix &head, const ProxyDraftHead &proxy,
                     const metal::MetalBuffer &pairs, uint32_t count, bool sequential = false,
                     uint32_t baseRow = 0) const;
  void proposeProxy(metal::CommandGraph &graph, const TextMatrix &head, const ProxyDraftHead &proxy,
                    const metal::MetalBuffer &input, const metal::MetalBuffer &rowParams,
                    const metal::MetalBuffer &idsOut, const metal::MetalBuffer &sampleDist, uint32_t rows) const;
  void projectArgmax(metal::CommandGraph &graph, const TextMatrix &head, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &idsOut, uint32_t rows, uint32_t allowMask,
                     std::span<const uint32_t> rowMasks = {}) const;
  void logitsArgmax(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &rowMasks,
                    const metal::MetalBuffer &idsOut, uint32_t rows, uint32_t outputs) const;
  void filterLogits(metal::CommandGraph &graph, const metal::MetalBuffer &logits,
                    const metal::MetalBuffer &filterRows, const metal::MetalBuffer &summaries,
                    const metal::MetalBuffer &tgSums, const metal::MetalBuffer &candidates, uint32_t rows,
                    uint32_t outputs) const;
  void packVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &anchorIds,
                     const metal::MetalBuffer &draftIds, const metal::MetalBuffer &meta,
                     const metal::MetalBuffer &targetIds, uint32_t lanes) const;
  void packDFlashVerifyIds(metal::CommandGraph &graph, const metal::MetalBuffer &treeTokens,
                           const metal::MetalBuffer &treeSizes, const metal::MetalBuffer &meta,
                           const metal::MetalBuffer &targetIds, uint32_t lanes) const;
  void packMtpCacheRows(metal::CommandGraph &graph, const metal::MetalBuffer &targetIds,
                        const metal::MetalBuffer &batchReadout, const metal::MetalBuffer &prevReadouts,
                        const metal::MetalBuffer &meta, const metal::MetalBuffer &mtpTokens,
                        const metal::MetalBuffer &mtpHidden, uint32_t maxCount, uint32_t lanes) const;
  void gatherRows(metal::CommandGraph &graph, const metal::MetalBuffer &src, const metal::MetalBuffer &indices,
                  const metal::MetalBuffer &dst, uint32_t count) const;

  metal::MetalBuffer prediction;

  metal::MetalBuffer streams, input, shortcut, update, pages;
  DeltaProductBuffers delta;

private:
  void projectPlanes(metal::CommandGraph &graph, const Projection &projection, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &out, uint32_t rows) const;
  metal::MetalBackend &backend_;
  // Whether the GPU is an M1's or M2's, whose attention kernels are sparse_attention_mma.metal's.
  bool mma_;
  DenseLinear linear_;
  // The IQ4_XS planes of a head whose rows the draft reads.
  [[nodiscard]] static const QuantizedSegment &draftHeadPlanes(const TextMatrix &head);
  Linear planeLinear_;
  LinearScratch planeScratch_;
  uint32_t capacity_, context_;
  metal::MetalBuffer zeros_, expanded_, latent_, logits_, routes_, grouped_, tileDescs_, groupedLatent_, scales_,
      expertHidden_, expertOut_, routedOut_, unpacked_;
  metal::MetalBuffer queries_, keys_, values_, indexQ_, indexK_, indexHeads_, scores_, positions_;
  metal::MetalBuffer selectScratch_, mqaPartials_, mqaMeta_;
  metal::MetalBuffer proxyXHalf_, proxyXBias_, proxyCandVal_, proxyCandRow_;
  std::vector<metal::MetalBuffer> scratch_;
};

} // namespace splash::ops
