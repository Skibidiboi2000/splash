#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/RowExchange.h"

#include <cstdint>

namespace splash::ops {

// The memory a Mac's GPU and its host share for the rows it exchanges with
// another Mac's GPU while a command of each runs (metal/abi/RowExchange.h):
// the lines this Mac sends, those it was sent, and the words the two signal
// each other through. One exchange each way uses it at a time.
struct ExchangeBuffers final {
  metal::MetalBuffer sent, received, words;

  // For exchanges of up to `values` values.
  [[nodiscard]] static ExchangeBuffers create(metal::MetalBackend &backend, uint32_t values);
  explicit operator bool() const noexcept { return bool(words); }
};

// The GPU's side of such exchanges. Each has a stamp, by which its lines and
// the wait for them are told from any other's.
class RowExchange final {
public:
  // The bytes of `values` values' lines.
  [[nodiscard]] static constexpr uint64_t lineBytes(uint32_t values) noexcept {
    return uint64_t{(values + SPLASH_EXCHANGE_LINE_VALUES - 1) / SPLASH_EXCHANGE_LINE_VALUES} *
           SPLASH_EXCHANGE_LINE_WORDS * sizeof(uint32_t);
  }
  // Tells the host that the command `stamp` runs.
  static void addBegin(metal::CommandGraph &graph, const ExchangeBuffers &buffers, uint32_t stamp);
  // Lines the first `values` bf16 values of `rows` up for the host.
  static void addSend(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t values,
                      const ExchangeBuffers &buffers, uint32_t stamp);
  // Waits, on the GPU, for the lines of `stamp` and writes their values to
  // `rows`, or adds them to the rows there.
  static void addReceive(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t values,
                         const ExchangeBuffers &buffers, uint32_t stamp, bool adds);
};

} // namespace splash::ops
