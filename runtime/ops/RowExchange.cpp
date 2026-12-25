#include "ops/RowExchange.hpp"

#include "ops/BufferExtent.hpp"

#include <cstring>
#include <utility>

namespace splash::ops {
namespace {

// The most loads a wait makes, 0.23 to 0.7 us each: 31 to 94 s, past the time in
// which the host gives an exchange up and ends the wait itself (ShareLink). An
// M1 Pro's GPU waited 14 s so and went on.
constexpr uint32_t kWaitLoads = 1U << 27;

constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

// A thread a line.
metal::DispatchSize lineGroups(uint32_t values) {
  const uint64_t lines = (uint64_t{values} + SPLASH_EXCHANGE_LINE_VALUES - 1) / SPLASH_EXCHANGE_LINE_VALUES;
  return {(lines + kThreads - 1) / kThreads, 1, 1};
}

} // namespace

ExchangeBuffers ExchangeBuffers::create(metal::MetalBackend &backend, uint32_t values) {
  const auto shared = [&](uint64_t bytes, const char *name) {
    metal::MetalBuffer buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, name);
    std::memset(buffer.contents(), 0, bytes);
    return buffer;
  };
  const uint64_t lines = RowExchange::lineBytes(values);
  return {shared(lines, "exchange sent"), shared(lines, "exchange received"),
          shared(SPLASH_EXCHANGE_WORDS * sizeof(uint32_t), "exchange words")};
}

void RowExchange::addBegin(metal::CommandGraph &graph, const ExchangeBuffers &buffers, uint32_t stamp) {
  graph.add("row_exchange_begin", {buffers.words}, RowExchangeParams{0, stamp, 0}, {1, 1, 1}, {1, 1, 1});
}

void RowExchange::addSend(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t values,
                          const ExchangeBuffers &buffers, uint32_t stamp) {
  requireBytes(rows, uint64_t{values} * sizeof(uint16_t), "exchange rows");
  requireBytes(buffers.sent, lineBytes(values), "exchange lines");
  graph.add("row_exchange_send", {std::move(rows), buffers.sent}, RowExchangeParams{values, stamp, 0},
            lineGroups(values));
}

void RowExchange::addReceive(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t values,
                             const ExchangeBuffers &buffers, uint32_t stamp, bool adds) {
  requireBytes(rows, uint64_t{values} * sizeof(uint16_t), "exchange rows");
  requireBytes(buffers.received, lineBytes(values), "exchange lines");
  graph.add("row_exchange_wait", {buffers.words, buffers.words}, RowExchangeParams{values, stamp, kWaitLoads},
            {1, 1, 1}, {1, 1, 1});
  graph.add(adds ? "row_exchange_add" : "row_exchange_receive", {buffers.received, std::move(rows), buffers.words},
            RowExchangeParams{values, stamp, 0}, lineGroups(values));
}

} // namespace splash::ops
