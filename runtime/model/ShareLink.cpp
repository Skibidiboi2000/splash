#include "model/ShareLink.hpp"

#include "metal/abi/RowExchange.h"
#include "model/SplitWire.hpp"

#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace splash::model {
namespace {

// The longest the start of an asked run may take, whose Mac may wire its weights
// again first, or end the prompt chunks it was sent before: as a pass may
// (kAnswerSeconds). No GPU waits meanwhile.
constexpr int kBeginSeconds = 100;

constexpr uint32_t kAsk = 0x4B534153;   // "SASK"
constexpr uint32_t kBegun = 0x4E474253; // "SBGN"
// The lines a piece of a message holds: 16 KiB.
constexpr uint32_t kPieceLines = 256;

// Whether `line` is whole, of `stamp`: `to` then holds it.
// The GPU writes it meanwhile: each look reads it from memory again.
bool takeLine(const uint32_t *line, uint32_t stamp, uint32_t *to) noexcept {
  __asm__ volatile("" ::: "memory");
  std::memcpy(to, line, SPLASH_EXCHANGE_LINE_WORDS * sizeof *to);
  uint32_t check = splash_exchange_seed(stamp);
  for (uint32_t word = 0; word < SPLASH_EXCHANGE_LINE_WORDS - 1; ++word) check ^= splash_exchange_part(to[word], word);
  return to[SPLASH_EXCHANGE_LINE_WORDS - 1] == check;
}

// Sleeps the waits' time away: two M1 Pros ran a cycle of 26 layers each in
// 179 ms where the thread slept between its looks at an exchange, whose cores
// then clock down, and in 165 ms with a look every few events, at 0.9 W of CPU
// on both (162 ms and 3.6 W with a look an event, 169 ms and 7.5 W with none).
void rest() noexcept {
  for (int event = 0; event < 4; ++event) __builtin_arm_wfe();
}

// Has the calling thread run as soon as it can, on a fast core, for as long as
// an exchange's work takes: its GPU, and the other Mac's, wait for it.
void prioritize() noexcept {
  mach_timebase_info_data_t base{};
  ::mach_timebase_info(&base);
  const auto ticks = [&](uint64_t microseconds) {
    return uint32_t(microseconds * 1000 * base.denom / base.numer);
  };
  thread_time_constraint_policy_data_t policy{
      .period = ticks(1500), .computation = ticks(900), .constraint = ticks(1000), .preemptible = 1};
  static_cast<void>(::thread_policy_set(::pthread_mach_thread_np(::pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                                        reinterpret_cast<thread_policy_t>(&policy),
                                        THREAD_TIME_CONSTRAINT_POLICY_COUNT));
}

} // namespace

// The memory may hold the lines of a connection before this one, whose stamps
// began elsewhere: none of them is taken for one of this one's.
ShareLink::ShareLink(int fd, Memory memory, AwakeClock::duration stall)
    : fd_(fd), memory_(memory), stall_(stall), next_(::arc4random()), staged_(size_t{kPieceLines} * SPLASH_EXCHANGE_LINE_WORDS) {
  split::tune(fd_, 0);
  // Every step of its thread's bounds its own wait: macOS blocks a send that
  // MSG_DONTWAIT alone asks not to.
  ::fcntl(fd_, F_SETFL, ::fcntl(fd_, F_GETFL) | O_NONBLOCK);
  std::memset(memory_.sent, 0, size_t{memory_.lines} * SPLASH_EXCHANGE_LINE_WORDS * sizeof(uint32_t));
  memory_.words[SPLASH_EXCHANGE_FAULTS] = 0;
  thread_ = std::thread([this] { serve(); });
}

ShareLink::~ShareLink() {
  {
    const std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  fail("the split ended");
  changed_.notify_all();
  thread_.join();
  for (Posts &posts : posts_)
    if (posts.thread.joinable()) posts.thread.join();
  ::close(fd_);
}

uint32_t ShareLink::stamps(uint32_t exchanges) noexcept { return next_.fetch_add(exchanges, std::memory_order_relaxed); }

std::string ShareLink::failure() const {
  const std::lock_guard lock(mutex_);
  return failure_;
}

void ShareLink::fail(const char *why) noexcept {
  {
    // Under the lock, as passed() and finish() look at it before they sleep.
    const std::lock_guard lock(mutex_);
    if (failure_.empty()) failure_ = why;
    failed_.store(true);
  }
  // The other Mac's run ends with the connection, this GPU's waits here.
  ::shutdown(fd_, SHUT_RDWR);
  release();
  changed_.notify_all();
}

void ShareLink::release() noexcept {
  memory_.words[SPLASH_EXCHANGE_ARRIVED] = last_.load();
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

template <class There> bool ShareLink::await(There &&there, AwakeClock::duration limit) {
  const auto deadline = AwakeClock::now() + limit;
  for (uint32_t looks = 1;; ++looks) {
    if (there()) return true;
    if (failed()) return false;
    if (looks % 256 == 0 && AwakeClock::now() > deadline) {
      fail("the other Mac stopped in the middle of a command");
      return false;
    }
    rest();
  }
}

bool ShareLink::write(const void *data, size_t bytes) {
  const auto *from = static_cast<const uint8_t *>(data);
  while (bytes) {
    ssize_t wrote = 0;
    if (!await([&] {
          wrote = ::send(fd_, from, bytes, 0);
          return wrote > 0 || (wrote < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
        }, stall_))
      return false;
    if (wrote < 0) {
      fail("the connection to the other Mac failed");
      return false;
    }
    from += wrote;
    bytes -= size_t(wrote);
  }
  return true;
}

bool ShareLink::read(void *data, size_t bytes) {
  auto *to = static_cast<uint8_t *>(data);
  while (bytes) {
    ssize_t got = 0;
    if (!await([&] {
          got = ::recv(fd_, to, bytes, 0);
          return got >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
        }, stall_))
      return false;
    if (got <= 0) {
      fail("the other Mac ended the connection");
      return false;
    }
    to += got;
    bytes -= size_t(got);
  }
  return true;
}

bool ShareLink::ask(const ShareAsk &ask) {
  if (failed()) return false;
  const uint32_t words[]{kAsk, ask.stamp, ask.exchanges, ask.rows};
  return write(words, sizeof words);
}

bool ShareLink::begun(uint32_t stamp) {
  uint32_t words[2]{};
  // The answer usually lies here already, and else that Mac wires its weights,
  // which takes far longer than a wake.
  pollfd wait{fd_, POLLIN, 0};
  if (!failed() && ::poll(&wait, 1, kBeginSeconds * 1000) > 0 && read(words, sizeof words) && words[0] == kBegun &&
      words[1] == stamp)
    return true;
  fail("the other Mac did not begin its part of a decode step");
  return false;
}

std::optional<ShareAsk> ShareLink::asked() {
  uint32_t words[4]{};
  if (failed() || !read(words, sizeof words)) return std::nullopt;
  if (words[0] != kAsk) {
    fail("the other Mac asked for something else than a part of a decode step");
    return std::nullopt;
  }
  return ShareAsk{words[1], words[2], words[3]};
}

void ShareLink::run(Side side, const ShareAsk &ask, uint32_t values, bool tells) {
  const uint32_t lines = (values + SPLASH_EXCHANGE_LINE_VALUES - 1) / SPLASH_EXCHANGE_LINE_VALUES;
  if (!ask.exchanges || !lines || lines > memory_.lines) {
    // Its GPU's waits then end at their own bound.
    fail("a shared decode step has more rows than its Macs exchange");
    return;
  }
  // None of the run's exchanges came yet, unless the link failed, which knew
  // of an older run's waits alone.
  last_.store(ask.stamp + ask.exchanges - 1);
  memory_.words[SPLASH_EXCHANGE_ARRIVED] = ask.stamp - 1;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (failed()) release();
  {
    const std::lock_guard lock(mutex_);
    run_ = Run{side, ask, lines, tells};
  }
  changed_.notify_all();
}

uint64_t ShareLink::post(Way way, void *rows, size_t bytes) {
  Posts &posts = posts_[size_t(way)];
  uint64_t number = 0;
  {
    const std::lock_guard lock(mutex_);
    posts.left.emplace_back(static_cast<uint8_t *>(rows), bytes);
    number = ++posts.posted;
    if (!posts.thread.joinable()) posts.thread = std::thread([this, way] { pass(way); });
  }
  changed_.notify_all();
  return number;
}

bool ShareLink::passed(Way way, uint64_t number) {
  const Posts &posts = posts_[size_t(way)];
  std::unique_lock lock(mutex_);
  changed_.wait(lock, [&] { return failed() || posts.passed >= number; });
  return !failed();
}

void ShareLink::pass(Way way) {
  ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  Posts &posts = posts_[size_t(way)];
  for (;;) {
    std::pair<uint8_t *, size_t> next;
    {
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [&] { return stopping_ || !posts.left.empty(); });
      if (stopping_) return;
      next = posts.left.front();
      posts.left.pop_front();
    }
    if (!failed() && passRows(way, next.first, next.second)) {
      const std::lock_guard lock(mutex_);
      ++posts.passed;
    }
    changed_.notify_all();
  }
}

// Rows come tens of milliseconds apart. The thread that takes them stays awake
// for them (rest()): where all of a Mac's threads sleep in between, its cores
// clock down, and 12 MB each way took two M1 Pros 22 ms in place of 9.
bool ShareLink::passRows(Way way, uint8_t *rows, size_t bytes) {
  while (bytes) {
    ssize_t count = 0;
    if (!await([&] {
          count = way == Way::Send ? ::send(fd_, rows, std::min(bytes, size_t{1} << 20), 0) : ::recv(fd_, rows, bytes, 0);
          return count >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
        }, std::chrono::seconds(kBeginSeconds)))
      return false;
    if (count <= 0) {
      fail("the connection to the other Mac ended");
      return false;
    }
    rows += count;
    bytes -= size_t(count);
  }
  return true;
}

bool ShareLink::finish() {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, [&] { return !run_; });
  return !failed();
}

bool ShareLink::whole() {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (memory_.words[SPLASH_EXCHANGE_FAULTS]) fail("rows arrived broken from the other Mac");
  return !failed();
}

void ShareLink::serve() {
  prioritize();
  for (;;) {
    Run run;
    {
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [&] { return run_ || stopping_; });
      if (stopping_) return;
      run = *run_;
    }
    // An exchange that came as another thread failed the link may have put
    // its own stamp over the last one.
    if (failed() || !exchange(run)) release();
    {
      const std::lock_guard lock(mutex_);
      run_.reset();
    }
    changed_.notify_all();
  }
}

bool ShareLink::exchange(const Run &run) {
  if (run.tells) {
    const uint32_t words[]{kBegun, run.ask.stamp};
    if (!await([&] { return memory_.words[SPLASH_EXCHANGE_BEGUN] == run.ask.stamp; },
               std::chrono::seconds(kBeginSeconds)) ||
        !write(words, sizeof words))
      return false;
  }
  for (uint32_t at = 0; at < run.ask.exchanges; ++at) {
    const uint32_t stamp = run.ask.stamp + at;
    const bool done = run.side == Side::Owner ? send(stamp, run.lines) && receive(stamp, run.lines)
                                              : receive(stamp, run.lines) && send(stamp, run.lines);
    if (!done) return false;
  }
  return true;
}

bool ShareLink::send(uint32_t stamp, uint32_t lines) {
  for (uint32_t first = 0; first < lines; first += kPieceLines) {
    const uint32_t count = std::min(kPieceLines, lines - first);
    for (uint32_t line = 0; line < count; ++line)
      if (!await([&] {
            return takeLine(memory_.sent + size_t{first + line} * SPLASH_EXCHANGE_LINE_WORDS, stamp,
                            staged_.data() + size_t{line} * SPLASH_EXCHANGE_LINE_WORDS);
          }, stall_))
        return false;
    if (!write(staged_.data(), size_t{count} * SPLASH_EXCHANGE_LINE_WORDS * sizeof(uint32_t))) return false;
  }
  return true;
}

bool ShareLink::receive(uint32_t stamp, uint32_t lines) {
  if (!read(memory_.received, size_t{lines} * SPLASH_EXCHANGE_LINE_WORDS * sizeof(uint32_t))) return false;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  memory_.words[SPLASH_EXCHANGE_ARRIVED] = stamp;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  return true;
}

} // namespace splash::model
