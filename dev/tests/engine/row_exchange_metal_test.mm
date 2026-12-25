// A dense FFN two Macs run together, each side of it in one running command: of a
// layer this Mac holds, its GPU's part of the channels, the rows it sends the
// other Mac and that one's part added to its own, against the FFN run whole; of a
// layer the other holds, the rows that Mac sends and this GPU's part of them,
// against that part run apart. The other Mac is a thread at the end of the link,
// which holds each message to the wire and answers with what this GPU ran for it
// before. A broken line is seen, and leaves NaN alone.
//
//   row-exchange METALLIB

#include "GgufFormatReference.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/RowExchange.h"
#include "model/ShareLink.hpp"
#include "model/SplitWire.hpp"
#include "ops/Linear.hpp"
#include "ops/RowExchange.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace splash;
using namespace splash::ops;
using namespace gguf_reference;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using model::ShareAsk;
using model::ShareLink;
using test::require;

constexpr uint32_t kHidden = 512, kChannels = 1024, kOwn = 768;
constexpr uint32_t kWords = SPLASH_EXCHANGE_LINE_WORDS;

MetalBuffer shared(MetalBackend &backend, uint64_t bytes) {
  MetalBuffer buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "row exchange test");
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

// A Q4_K projection of the native rows `rows`, `outputs` of `inputs` values.
Projection projection(MetalBackend &backend, const std::vector<uint8_t> &rows, uint32_t outputs, uint32_t inputs) {
  const Fmt format = fmtNamed("q4k");
  const Packed planes = repack(format, rows, outputs, inputs, nullptr);
  const auto upload = [&](const std::vector<uint8_t> &bytes) {
    MetalBuffer buffer = shared(backend, std::max<size_t>(bytes.size(), 4));
    std::memcpy(buffer.contents(), bytes.data(), bytes.size());
    return buffer;
  };
  BlockWeights weights;
  weights.segments.push_back(QuantizedSegment::planes(format, outputs, inputs, upload(planes.w0),
                                                      kQuantFormats[format].plane1_bytes ? upload(planes.w1) : MetalBuffer{},
                                                      upload(planes.meta)));
  return Projection(outputs, inputs, std::move(weights));
}

// The channels [first, first + count) of an FFN's native tensors.
struct Part final {
  Projection gate, up, down;
  [[nodiscard]] SwiGluProjections ffn() const { return {&gate, &up, &down}; }
};
struct Ffn final {
  std::vector<uint8_t> gate, up, down;
  [[nodiscard]] Part part(MetalBackend &backend, uint32_t first, uint32_t count) const {
    const size_t input = rowBytes(fmtNamed("q4k"), kHidden), whole = rowBytes(fmtNamed("q4k"), kChannels);

    const auto rowsOf = [&](const std::vector<uint8_t> &tensor) {
      return std::vector<uint8_t>(tensor.begin() + ptrdiff_t(first * input), tensor.begin() + ptrdiff_t((first + count) * input));
    };
    std::vector<uint8_t> columns;
    const size_t blocks = whole / (kChannels / 256), firstBlock = first / 256, countBlocks = count / 256;

    for (uint32_t row = 0; row < kHidden; ++row) {
      const auto at = down.begin() + ptrdiff_t(row * whole + firstBlock * blocks);
      columns.insert(columns.end(), at, at + ptrdiff_t(countBlocks * blocks));
    }
    return {projection(backend, rowsOf(gate), count, kHidden), projection(backend, rowsOf(up), count, kHidden),
            projection(backend, columns, kHidden, count)};
  }
};

// The other Mac's end of the link: the lines of each exchange as they came, and
// the lines `answers` gives for it.
void otherMac(int fd, uint32_t stamp, uint32_t exchanges, uint32_t values, const std::vector<std::vector<uint16_t>> &sent,
              const std::vector<std::vector<uint16_t>> &answers, int broken, bool owns, std::atomic<bool> &sound) {
  const uint32_t lines = uint32_t(RowExchange::lineBytes(values) / (kWords * 4));
  std::vector<uint32_t> message(size_t{lines} * kWords);
  // The Mac that owns the layers hears first that this GPU began.
  uint32_t begun[2]{};
  if (owns && (!model::split::readExact(fd, begun, sizeof begun) || begun[1] != stamp)) sound = false;
  const auto hears = [&](uint32_t at) {
    if (!model::split::readExact(fd, message.data(), message.size() * 4)) return false;
    for (uint32_t line = 0; line < lines; ++line) {
      const uint32_t *words = message.data() + size_t{line} * kWords;
      uint32_t check = splash_exchange_seed(stamp + at);
      for (uint32_t word = 0; word + 1 < kWords; ++word) check ^= splash_exchange_part(words[word], word);
      const size_t first = size_t{line} * SPLASH_EXCHANGE_LINE_VALUES;
      const size_t count = std::min<size_t>(SPLASH_EXCHANGE_LINE_VALUES, values - first);
      if (check != words[kWords - 1] || std::memcmp(words, sent[at].data() + first, count * 2)) sound = false;
    }
    return true;
  };
  const auto says = [&](uint32_t at) {
    std::ranges::fill(message, 0U);
    for (uint32_t line = 0; line < lines; ++line) {
      uint32_t *words = message.data() + size_t{line} * kWords;
      const size_t first = size_t{line} * SPLASH_EXCHANGE_LINE_VALUES;
      std::memcpy(words, answers[at].data() + first, std::min<size_t>(SPLASH_EXCHANGE_LINE_VALUES, values - first) * 2);
      uint32_t check = splash_exchange_seed(stamp + at);
      for (uint32_t word = 0; word + 1 < kWords; ++word) check ^= splash_exchange_part(words[word], word);
      words[kWords - 1] = broken == int(at) && line == lines / 2 ? ~check : check;
    }
    if (::write(fd, message.data(), message.size() * 4) != ssize_t(message.size() * 4)) sound = false;
  };
  for (uint32_t at = 0; at < exchanges; ++at) {
    if (owns) says(at);
    if (!hears(at)) return;
    if (!owns) says(at);
  }
}

float valueOf(uint16_t bits) {
  const uint32_t wide = uint32_t{bits} << 16;
  float value = 0;
  std::memcpy(&value, &wide, 4);
  return value;
}

void sharedFfn(MetalBackend &backend, uint32_t rows, int broken) {
  constexpr uint32_t kExchanges = 26;
  std::mt19937 random(rows);
  const Fmt q4k = fmtNamed("q4k");
  const Ffn ffn{makeNative(q4k, kChannels, kHidden, random), makeNative(q4k, kChannels, kHidden, random),
                makeNative(q4k, kHidden, kChannels, random)};
  const Part whole = ffn.part(backend, 0, kChannels), own = ffn.part(backend, 0, kOwn),
             other = ffn.part(backend, kOwn, kChannels - kOwn);
  const Linear linear(backend.capabilities(), Int8Activations::Off, StepKind::Decode);
  const uint32_t values = rows * kHidden, stored = std::max(rows, 64U);
  LinearScratchSize size;
  for (const Part *part : {&whole, &own, &other}) {
    size.include(linear.scratchSize(part->gate.shape(), rows));
    size.include(linear.scratchSize(part->down.shape(), rows));
  }
  const auto optional = [&](uint64_t bytes) { return bytes ? shared(backend, bytes) : MetalBuffer{}; };
  const LinearScratch scratch{optional(size.input), optional(size.sums), optional(size.partials), optional(size.counters),
                              optional(size.rotated)};
  const PrefillFfnBuffers step{shared(backend, uint64_t{stored} * kHidden * 2), shared(backend, uint64_t{stored} * kChannels * 2),
                               shared(backend, uint64_t{stored} * kChannels * 2), scratch};
  const auto run = [&](CommandGraph &graph, const Part &part, const MetalBuffer &input, const MetalBuffer &output) {
    PrefillFfnBuffers buffers = step;
    buffers.normalized = input;
    linear.addGateUp(graph, part.ffn(), buffers, rows, rows, PreparedInput{input, LinearInput::Plain});
    linear.addProjection(graph, buffers.intermediate, part.down, output, rows, buffers.scratch, rows);
  };
  // Each exchange's input rows, the FFN's rows of them, and the other Mac's part.
  std::vector<MetalBuffer> inputs, wholes, others, outputs;
  std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
  for (uint32_t at = 0; at < kExchanges; ++at) {
    MetalBuffer input = shared(backend, uint64_t{stored} * kHidden * 2);
    for (uint32_t value = 0; value < values; ++value) static_cast<__bf16 *>(input.contents())[value] = __bf16(unit(random));
    inputs.push_back(input);
    for (auto *rowsOf : {&wholes, &others, &outputs}) rowsOf->push_back(shared(backend, uint64_t{stored} * kHidden * 2));
    CommandGraph graph;
    run(graph, whole, input, wholes.back());
    run(graph, other, input, others.back());
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }
  const auto copies = [&](const std::vector<MetalBuffer> &buffers) {
    std::vector<std::vector<uint16_t>> result;
    for (const MetalBuffer &buffer : buffers) {
      const auto *at = static_cast<const uint16_t *>(buffer.contents());
      result.emplace_back(at, at + values);
    }
    return result;
  };
  const std::vector<std::vector<uint16_t>> sent = copies(inputs), answers = copies(others);
  const MetalBuffer received = shared(backend, uint64_t{stored} * kHidden * 2);

  for (const bool helps : {false, true}) {
  const ExchangeBuffers lines = ExchangeBuffers::create(backend, values);
  std::array<int, 2> fds{};
  require(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()) == 0, "no socket pair");
  ShareLink link(fds[0], {static_cast<uint32_t *>(lines.sent.contents()), static_cast<uint32_t *>(lines.received.contents()),
                          static_cast<volatile uint32_t *>(lines.words.contents()),
                          uint32_t(RowExchange::lineBytes(values) / (kWords * 4))});
  const ShareAsk ask{link.stamps(kExchanges), kExchanges, rows};
  std::atomic<bool> sound{true};
  // What a broken line spoils of a helper's part goes back to the other Mac.
  std::thread mac([&] {
    std::atomic<bool> ignored{true};
    otherMac(fds[1], ask.stamp, kExchanges, values, helps ? answers : sent, helps ? sent : answers, broken, helps,
             helps && broken >= 0 ? ignored : sound);
  });
  link.run(helps ? ShareLink::Side::Helper : ShareLink::Side::Owner, ask, values, helps);
  CommandGraph graph;
  if (helps) RowExchange::addBegin(graph, lines, ask.stamp);
  for (uint32_t at = 0; at < kExchanges; ++at) {
    if (helps) {
      RowExchange::addReceive(graph, received, values, lines, ask.stamp + at, false);
      run(graph, other, received, outputs[at]);
      RowExchange::addSend(graph, outputs[at], values, lines, ask.stamp + at);
    } else {
      RowExchange::addSend(graph, inputs[at], values, lines, ask.stamp + at);
      run(graph, own, inputs[at], outputs[at]);
      RowExchange::addReceive(graph, outputs[at], values, lines, ask.stamp + at, true);
    }
    if (at % 5 == 4) graph.split();
  }
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  const bool finished = link.finish(), clean = link.whole();
  ::shutdown(fds[1], SHUT_RDWR);
  mac.join();
  ::close(fds[1]);
  const std::string at = std::string(helps ? " as the helper" : " as the owner") + " at " + std::to_string(rows) + " rows";
  require(sound && finished, "the other Mac did not get the rows this GPU sent" + at);
  require(clean == (broken < 0), broken < 0 ? "whole lines counted as broken" + at : "a broken line went unnoticed" + at);
  double worst = 0;
  for (uint32_t exchange = 0; exchange < kExchanges; ++exchange) {
    const auto *got = static_cast<const uint16_t *>(outputs[exchange].contents());
    const auto *expected = static_cast<const uint16_t *>((helps ? others : wholes)[exchange].contents());
    double error = 0, power = 0;
    uint32_t lost = 0;
    for (uint32_t value = 0; value < values; ++value) {
      const double a = valueOf(got[value]), b = valueOf(expected[value]);
      if (std::isnan(a)) {
        ++lost;
        continue;
      }
      error += (a - b) * (a - b), power += b * b;
    }
    if (helps && broken == int(exchange)) {
      require(lost, "a broken line's rows are not NaN" + at);
      continue;
    }
    require(lost == (broken == int(exchange) ? SPLASH_EXCHANGE_LINE_VALUES : 0U), "a broken line's rows are not NaN alone" + at);
    worst = std::max(worst, std::sqrt(error / power));
  }
  // Each of the two parts and their sum round once to bf16's 8 bits, where the
  // whole rounds once.
  // A helper's part is the same rows through the same kernels.
  require(helps ? worst == 0 : worst < 0x1p-7,
          (helps ? "a part of the rows that crossed is another's" : "two Macs' parts of an FFN do not add up to it") + at +
              ": " + std::to_string(worst));
  std::cout << " " << at << ", " << (broken < 0 ? "whole" : "a broken line") << ": relative error " << worst << '\n';
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: row-exchange METALLIB");
      MetalBackend backend(argv[1]);
      for (const uint32_t rows : {1U, 2U, 8U, 16U}) sharedFfn(backend, rows, -1);
      sharedFfn(backend, 8, 25);
      std::cout << "row-exchange: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "row-exchange: " << error.what() << '\n';
      return 1;
    }
  }
}
