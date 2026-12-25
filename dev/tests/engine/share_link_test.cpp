// The exchanges two Macs' GPUs make inside their commands, over a socket pair,
// with a thread for each GPU that does with the memory it shares with its host
// what the kernels do (kernels/shared/row_exchange.metal): every line comes
// whole and in its turn, and a Mac that ends, stalls or sends broken lines fails
// the link on both sides, whose waits then end.

#include "AwakeClock.hpp"
#include "metal/abi/RowExchange.h"
#include "model/ShareLink.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using splash::AwakeClock;
using splash::model::ShareAsk;
using splash::model::ShareLink;

int failures = 0;

void expect(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

constexpr uint32_t kValues = 8 * 6656, kWords = SPLASH_EXCHANGE_LINE_WORDS;
constexpr uint32_t kLines = (kValues + SPLASH_EXCHANGE_LINE_VALUES - 1) / SPLASH_EXCHANGE_LINE_VALUES;

// One Mac: its link, and its GPU's side of the memory.
struct Mac final {
  std::vector<uint32_t> sent = std::vector<uint32_t>(kLines * kWords, 0xffffffffU),
                        received = std::vector<uint32_t>(kLines * kWords, 0xffffffffU),
                        words = std::vector<uint32_t>(SPLASH_EXCHANGE_WORDS, 0xffffffffU);
  std::unique_ptr<ShareLink> link;

  explicit Mac(int fd)
      : link(std::make_unique<ShareLink>(
            fd, ShareLink::Memory{sent.data(), received.data(), words.data(), kLines}, std::chrono::seconds(1))) {}
  volatile uint32_t &word(uint32_t at) { return const_cast<volatile uint32_t &>(words[at]); }

  // The word a run's exchange `stamp` carries at `at`, of the side `side`.
  static uint32_t value(uint32_t stamp, uint32_t at, uint32_t side) { return stamp * 2654435761U ^ at * 40503U ^ side; }

  void send(uint32_t stamp, uint32_t side, std::optional<uint32_t> broken = {}) {
    for (uint32_t line = 0; line < kLines; ++line) {
      volatile uint32_t *out = sent.data() + line * kWords;
      uint32_t check = splash_exchange_seed(stamp);
      for (uint32_t at = 0; at + 1 < kWords; ++at) {
        const uint32_t bits = value(stamp, line * kWords + at, side);
        check ^= splash_exchange_part(bits, at);
        out[at] = bits;
      }
      std::atomic_thread_fence(std::memory_order_seq_cst);
      out[kWords - 1] = broken == line ? check ^ 1 : check;
    }
  }
  // Waits as the GPU does, then whether every line is the other side's.
  bool receive(uint32_t stamp, uint32_t side) {
    while (int32_t(word(SPLASH_EXCHANGE_ARRIVED) - stamp) < 0) __builtin_arm_yield();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (uint32_t line = 0; line < kLines; ++line) {
      const uint32_t *in = received.data() + line * kWords;
      uint32_t check = splash_exchange_seed(stamp);
      for (uint32_t at = 0; at + 1 < kWords; ++at) {
        check ^= splash_exchange_part(in[at], at);
        if (in[at] != value(stamp, line * kWords + at, side)) return false;
      }
      if (in[kWords - 1] != check) return false;
    }
    return true;
  }
  // The GPU's part of a run: how many of its exchanges came whole.
  uint32_t own(const ShareAsk &ask) {
    uint32_t whole = 0;
    for (uint32_t at = 0; at < ask.exchanges; ++at) {
      send(ask.stamp + at, 1);
      whole += receive(ask.stamp + at, 2);
    }
    return whole;
  }
  uint32_t help(const ShareAsk &ask) {
    word(SPLASH_EXCHANGE_BEGUN) = ask.stamp;
    uint32_t whole = 0;
    for (uint32_t at = 0; at < ask.exchanges; ++at) {
      whole += receive(ask.stamp + at, 1);
      send(ask.stamp + at, 2);
    }
    return whole;
  }
};

struct Pair final {
  std::unique_ptr<Mac> head, stage;
  Pair() {
    std::array<int, 2> fds{};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()) != 0) throw std::runtime_error("no socket pair");
    head = std::make_unique<Mac>(fds[0]);
    stage = std::make_unique<Mac>(fds[1]);
  }
};

double since(AwakeClock::time_point start) { return std::chrono::duration<double>(AwakeClock::now() - start).count(); }

// Decode steps as a head runs them: the stage's part of its layers, asked for,
// then its own part of the stage's.
void runs() {
  Pair macs;
  constexpr uint32_t kSteps = 40, kLayers = 26;
  std::atomic<uint32_t> stageWhole{0};
  std::atomic<bool> stageSound{true};
  std::thread stage([&] {
    for (uint32_t step = 0; step < kSteps; ++step) {
      const std::optional<ShareAsk> ask = macs.stage->link->asked();
      if (!ask) return stageSound.store(false);
      macs.stage->link->run(ShareLink::Side::Helper, *ask, kValues, true);
      stageWhole += macs.stage->help(*ask);
      if (!macs.stage->link->finish() || !macs.stage->link->whole()) stageSound = false;
      const ShareAsk mine{ask->stamp + ask->exchanges, kLayers, ask->rows};
      macs.stage->link->run(ShareLink::Side::Owner, mine, kValues);
      stageWhole += macs.stage->own(mine);
      if (!macs.stage->link->finish() || !macs.stage->link->whole()) stageSound = false;
    }
  });
  uint32_t whole = 0;
  bool sound = true;
  for (uint32_t step = 0; step < kSteps; ++step) {
    const uint32_t stamp = macs.head->link->stamps(2 * kLayers);
    const ShareAsk own{stamp, kLayers, 8}, other{stamp + kLayers, kLayers, 8};
    sound = sound && macs.head->link->ask(own) && macs.head->link->begun(stamp);
    macs.head->link->run(ShareLink::Side::Owner, own, kValues);
    whole += macs.head->own(own);
    sound = sound && macs.head->link->finish() && macs.head->link->whole();
    macs.head->link->run(ShareLink::Side::Helper, other, kValues);
    whole += macs.head->help(other);
    sound = sound && macs.head->link->finish();
  }
  stage.join();
  expect(sound && stageSound, "the runs of forty decode steps end without a failure");
  expect(whole == 2 * kSteps * kLayers && stageWhole == whole, "every exchange came whole and in its turn, both ways");
}

// The other Mac goes away in the middle of a run: this one's GPU is let go, at
// once, and the link says so from then on.
void ends() {
  Pair macs;
  const ShareAsk ask{macs.head->link->stamps(26), 26, 8};
  macs.stage->link->run(ShareLink::Side::Helper, ask, kValues);
  macs.head->link->run(ShareLink::Side::Owner, ask, kValues);
  std::thread helper([&] {
    static_cast<void>(macs.stage->receive(ask.stamp, 1));
    macs.stage->send(ask.stamp, 2);
    static_cast<void>(macs.stage->receive(ask.stamp + 1, 1));
    macs.stage->link->fail("gone");
  });
  const auto start = AwakeClock::now();
  const uint32_t whole = macs.head->own(ask);
  expect(!macs.head->link->finish() && macs.head->link->failed() && whole < 26 && since(start) < 1.5,
         "a Mac that ends lets the other's waits go at once");
  helper.join();
  static_cast<void>(macs.stage->link->finish());
  const ShareAsk next{macs.head->link->stamps(26), 26, 8};
  expect(!macs.head->link->ask(next), "a failed link asks for nothing");
  macs.head->link->run(ShareLink::Side::Owner, next, kValues);
  static_cast<void>(macs.head->own(next));
  expect(!macs.head->link->finish(), "a run on a failed link ends, its waits let go");
}

// The other Mac holds the connection but no longer answers.
void stalls() {
  Pair macs;
  const ShareAsk ask{macs.head->link->stamps(26), 26, 8};
  macs.head->link->run(ShareLink::Side::Owner, ask, kValues);
  const auto start = AwakeClock::now();
  static_cast<void>(macs.head->own(ask));
  const double seconds = since(start);
  expect(!macs.head->link->finish() && seconds > 0.9 && seconds < 3, "a Mac that stalls is given up after a while");
}

// A line that never becomes whole is not sent on, and a GPU that read one fails
// the link after its command.
void broken() {
  {
    Pair macs;
    const ShareAsk ask{macs.head->link->stamps(1), 1, 8};
    macs.head->link->run(ShareLink::Side::Owner, ask, kValues);
    macs.head->send(ask.stamp, 1, kLines - 1);
    expect(!macs.head->link->finish(), "a broken line never leaves");
  }
  Pair macs;
  expect(macs.head->link->whole(), "a new link has no faults, whatever its memory held");
  macs.head->word(SPLASH_EXCHANGE_FAULTS) = 1;
  expect(!macs.head->link->whole() && macs.head->link->failed() && !macs.head->link->failure().empty(),
         "a fault the GPU counted fails the link");
}

// The check tells a line from one that differs from it in the same bits of any
// two of its words, signs among them.
void checks() {
  for (uint32_t bit = 0; bit < 32; ++bit)
    for (uint32_t a = 0; a + 1 < kWords; ++a)
      for (uint32_t b = a + 1; b + 1 < kWords; ++b) {
        const uint32_t flip = 1U << bit;
        // Of a line of zeros and of one of signs.
        for (const uint32_t word : {0U, 0x80008000U}) {
          const uint32_t before = splash_exchange_part(word, a) ^ splash_exchange_part(word, b);
          const uint32_t after = splash_exchange_part(word ^ flip, a) ^ splash_exchange_part(word ^ flip, b);
          if (before == after) return expect(false, "two words that differ alike pass the check");
        }
      }
}

// What the other end says is held to the wire.
void asks() {
  std::array<int, 2> fds{};
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()) != 0) throw std::runtime_error("no socket pair");
  Mac stage(fds[1]);
  const std::array<uint32_t, 4> words{1, 2, 3, 4};
  expect(::write(fds[0], words.data(), sizeof words) == sizeof words && !stage.link->asked() && stage.link->failed(),
         "another message than an ask fails the link");
  ::close(fds[0]);
  Pair macs;
  macs.head->link->run(ShareLink::Side::Owner, {1, 26, 16}, 2 * kValues);
  expect(!macs.head->link->finish(), "a run of more rows than the memory holds is refused");
  macs.stage.reset();
  expect(!macs.head->link->begun(1), "a Mac that ended begins nothing");
}

// A prompt's rows, past what a socket takes at once: both Macs send while both
// receive, each way in the order posted; a run of the GPUs' exchanges may follow;
// and a Mac that ends lets the other's waits go.
void passesRows() {
  using Way = ShareLink::Way;
  Pair macs;
  constexpr uint32_t kSteps = 6;
  constexpr size_t kBytes = (size_t{3} << 20) + 7;
  std::array<std::atomic<uint32_t>, 2> whole{};
  const auto run = [&](Mac &mac, uint32_t me) {
    std::vector<uint8_t> rows(kBytes), sum(kBytes / 2), brought(kBytes), returned(kBytes / 2);
    for (uint32_t step = 0; step < kSteps; ++step) {
      std::memset(rows.data(), int(step * 4 + me), rows.size());
      const uint64_t sent = mac.link->post(Way::Send, rows.data(), rows.size());
      const uint64_t came = mac.link->post(Way::Receive, brought.data(), brought.size());
      const uint64_t back = mac.link->post(Way::Receive, returned.data(), returned.size());
      const auto all = [&](const std::vector<uint8_t> &bytes, uint32_t value) {
        return std::ranges::all_of(bytes, [&](uint8_t byte) { return byte == uint8_t(value); });
      };
      if (!mac.link->passed(Way::Receive, came)) return;
      const bool asked = all(brought, step * 4 + 1 - me);
      std::memset(sum.data(), brought.front() + 100, sum.size());
      const uint64_t gave = mac.link->post(Way::Send, sum.data(), sum.size());
      if (!mac.link->passed(Way::Receive, back) || !mac.link->passed(Way::Send, std::max(sent, gave))) return;
      whole[me] += asked && all(returned, step * 4 + me + 100);
    }
  };
  std::thread stage([&] { run(*macs.stage, 1); });
  run(*macs.head, 0);
  stage.join();
  expect(whole[0] == kSteps && whole[1] == kSteps, "a prompt's rows cross both ways at once, whole and in their turn");
  const ShareAsk ask{7, 3, 1};
  std::thread helps([&] {
    macs.stage->link->run(ShareLink::Side::Helper, ask, kValues);
    macs.stage->help(ask);
  });
  macs.head->link->run(ShareLink::Side::Owner, ask, kValues);
  expect(macs.head->own(ask) == ask.exchanges && macs.head->link->finish(), "a run follows a prompt's rows");
  helps.join();
  expect(macs.stage->link->finish(), "a run follows a prompt's rows on the other Mac too");
  std::vector<uint8_t> never(kBytes);
  const uint64_t number = macs.head->link->post(Way::Receive, never.data(), never.size());
  std::thread ends([&] { macs.stage.reset(); });
  expect(!macs.head->link->passed(Way::Receive, number) && macs.head->link->failed(),
         "a Mac that ends lets the other's waits go");
  ends.join();
}

} // namespace

int main() {
  runs();
  passesRows();
  ends();
  stalls();
  broken();
  checks();
  asks();
  if (failures) return 1;
  std::printf("share-link: PASS\n");
  return 0;
}
