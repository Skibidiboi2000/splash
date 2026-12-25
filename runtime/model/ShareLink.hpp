#pragma once

#include "AwakeClock.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace splash::model {

// What a Mac asks of the other of its split: its GPU's part of the FFNs of the
// layers [0, exchanges) the asking one runs next, for `rows` rows, in
// exchanges stamped from `stamp` on.
struct ShareAsk final {
  uint32_t stamp = 0, exchanges = 0, rows = 0;
  bool operator==(const ShareAsk &) const = default;
};

// The host's side of the row exchanges two Macs' GPUs make inside their running
// commands (ops/RowExchange.hpp), over a connection of their own: a thread
// takes the lines its GPU lined up, as each comes whole, to the other Mac, and
// brings that one's in, for as many exchanges as a run has. A GPU does not wait
// for a Mac that stopped: the run ends after seconds, here and there, its waits
// let go, and the link stays failed.
class ShareLink final {
public:
  // The memory of its exchanges (ops::ExchangeBuffers).
  struct Memory final {
    uint32_t *sent = nullptr;
    uint32_t *received = nullptr;
    volatile uint32_t *words = nullptr;
    uint32_t lines = 0; // of `sent` and of `received`
  };
  // Which half of each exchange comes first here: the Mac whose layers run
  // sends their rows and gets its helper's part back.
  enum class Side : uint8_t { Owner, Helper };

  // Takes the connection `fd`. A step of a run that takes longer than `stall`
  // ends it: a Mac busy with something else comes back well before.
  ShareLink(int fd, Memory memory, AwakeClock::duration stall = std::chrono::seconds(20));
  ~ShareLink();
  ShareLink(const ShareLink &) = delete;
  ShareLink &operator=(const ShareLink &) = delete;

  [[nodiscard]] int descriptor() const noexcept { return fd_; }
  // Stamps of `exchanges` exchanges to come, which no others had.
  [[nodiscard]] uint32_t stamps(uint32_t exchanges) noexcept;

  // Asks the other Mac for a run (its engine reads it: asked()); then waits
  // until that Mac's GPU began it, so that this one's never waits for a Mac
  // still building or wiring its command. False once the link failed.
  bool ask(const ShareAsk &ask);
  bool begun(uint32_t stamp);
  // Reads what the other Mac asked, once descriptor() is readable; none for a
  // connection that ended or said something else.
  [[nodiscard]] std::optional<ShareAsk> asked();

  // Starts a run of `ask`'s exchanges of `values` values each way, before the
  // GPU's command that makes them is submitted: the helper of an asked run
  // tells the other Mac once its GPU began it (`tells`). finish() waits for
  // its end; false once the link failed, whose rows are then garbage.
  void run(Side side, const ShareAsk &ask, uint32_t values, bool tells = false);
  bool finish();
  // Rows the hosts pass on as they lie in memory, between runs, where a
  // command is too long for a GPU to wait inside it: its host steps post them
  // and wait for them (passed). A thread each way passes them in the order
  // posted, which is the order the other Mac posts its own of that way. Returns
  // the post's number of that way.
  enum class Way : uint8_t { Send, Receive };
  uint64_t post(Way way, void *rows, size_t bytes);
  // Waits until that post was passed; false once the link failed.
  bool passed(Way way, uint64_t number);
  // Whether every line this Mac's GPU read was whole, read after its command
  // completed; one that was not fails the link.
  bool whole();

  [[nodiscard]] bool failed() const noexcept { return failed_.load(std::memory_order_acquire); }
  // Fails the link, and lets go of the GPU's waits.
  void fail(const char *why) noexcept;
  [[nodiscard]] std::string failure() const;

private:
  struct Run final {
    Side side = Side::Owner;
    ShareAsk ask{};
    uint32_t lines = 0;
    bool tells = false;
  };
  // What was posted one way, and the thread that passes it.
  struct Posts final {
    std::deque<std::pair<uint8_t *, size_t>> left;
    uint64_t posted = 0, passed = 0;
    std::thread thread;
  };
  void serve();
  void pass(Way way);
  bool passRows(Way way, uint8_t *rows, size_t bytes);
  bool exchange(const Run &run);
  // This GPU's lines of `stamp`, sent as they come; the other's, whole.
  bool send(uint32_t stamp, uint32_t lines);
  bool receive(uint32_t stamp, uint32_t lines);
  bool write(const void *data, size_t bytes);
  bool read(void *data, size_t bytes);
  // Until `there` says so, at most `limit`.
  template <class There> bool await(There &&there, AwakeClock::duration limit);
  // Lets every wait of the run under way go.
  void release() noexcept;

  const int fd_;
  const Memory memory_;
  const AwakeClock::duration stall_;
  std::atomic<bool> failed_{false};
  std::atomic<uint32_t> next_;
  // The last stamp of the run under way, which lets every wait of it go.
  std::atomic<uint32_t> last_{0};
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::string failure_;
  std::optional<Run> run_;
  std::array<Posts, 2> posts_;
  bool stopping_ = false;
  std::vector<uint32_t> staged_;
  std::thread thread_;
};

} // namespace splash::model
