// The split's Remote over a socket pair, with a thread answering as a stage
// does: a pass's rows go out and the stage's come back into the same buffer,
// and a stage that goes away loses the link.

#include "model/NemoSplit.hpp"
#include "model/Remote.hpp"
#include "model/SplitWire.hpp"
#include "model/StagePages.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace split = splash::model::split;
using splash::model::RemotePass;
using splash::model::SocketRemote;

int failures = 0;

void expect(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

struct Message final {
  split::Header header;
  std::vector<uint8_t> payload;
  [[nodiscard]] std::vector<uint32_t> words() const {
    std::vector<uint32_t> out(payload.size() / sizeof(uint32_t));
    std::memcpy(out.data(), payload.data(), out.size() * sizeof(uint32_t));
    return out;
  }
};

bool receive(int fd, Message *message) {
  if (!split::readHeader(fd, &message->header)) return false;
  message->payload.resize(size_t(message->header.bytes));
  return split::readExact(fd, message->payload.data(), message->payload.size());
}

bool answer(int fd, const Message &message, const std::vector<uint8_t> &payload = {}, uint16_t flags = 0) {
  split::Header h = message.header;
  h.flags = flags;
  return split::writeMessage(fd, h, payload.data(), payload.size());
}

bool refuse(int fd, const Message &message, const std::string &why) {
  return answer(fd, message, {why.begin(), why.end()}, split::kFail);
}

std::vector<uint8_t> bytesOf(const std::string &text) { return {text.begin(), text.end()}; }

// A link whose other end `stage` serves on its own thread. The stage's end
// closes as its thread returns.
class Link final {
public:
  explicit Link(std::function<void(int)> stage) {
    std::array<int, 2> fds{};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()) != 0) throw std::runtime_error("no socket pair");
    remote_ = std::make_shared<SocketRemote>(fds[0]);
    thread_ = std::thread([fd = fds[1], stage = std::move(stage)] {
      stage(fd);
      ::close(fd);
    });
  }
  // Every message is sent: waits for the stage to have read them.
  void finish() {
    remote_.reset();
    if (thread_.joinable()) thread_.join();
  }
  ~Link() { finish(); }
  SocketRemote *operator->() const { return remote_.get(); }
  const std::shared_ptr<SocketRemote> &shared() const { return remote_; }

private:
  std::shared_ptr<SocketRemote> remote_;
  std::thread thread_;
};

// Rows of `rowBytes`, all of them read back unless `back` says fewer.
RemotePass passOf(std::vector<uint8_t> &stream, int rows, split::Op kind = split::kStep, int back = -1) {
  RemotePass pass;
  pass.kind = kind;
  pass.seq = 1;
  pass.rows = rows;
  pass.stream = stream.data();
  pass.rowBytes = stream.size() / size_t(rows);
  pass.back = back < 0 ? rows : back;
  return pass;
}

// A listener on this Mac, and its port.
int listenHere(sockaddr_in *address) {
  *address = {};
  address->sin_family = AF_INET;
  address->sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t length = sizeof *address;
  const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listener < 0 || ::bind(listener, reinterpret_cast<sockaddr *>(address), sizeof *address) != 0 ||
      ::listen(listener, 4) != 0 || ::getsockname(listener, reinterpret_cast<sockaddr *>(address), &length) != 0)
    throw std::runtime_error("no listener");
  return listener;
}
int dialHere(uint32_t port) {
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = htons(uint16_t(port));
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (::connect(fd, reinterpret_cast<const sockaddr *>(&address), sizeof address) != 0) throw std::runtime_error("no door");
  return fd;
}

// The second connection of a split that shares its layers: the stage's door
// takes its head's alone, whoever comes before it, and a head whose key gets no
// answer shares over none.
void shares() {
  sockaddr_in address{};
  const int listener = listenHere(&address);
  const std::string port = std::to_string(ntohs(address.sin_port));
  // Whether strangers come first: one that says nothing and one with another
  // key; and whether the door opens at all.
  for (const auto &[strangers, opens] : {std::pair{false, true}, std::pair{true, true}, std::pair{false, false}}) {
    std::atomic<int> second{-1};
    std::thread stage([&, strangers = strangers, opens = opens] {
      const int fd = ::accept(listener, nullptr, nullptr);
      Message message;
      if (!receive(fd, &message)) return;
      std::optional<split::ShareDoor> door = split::ShareDoor::open(fd);
      if (!door) return;
      std::vector<int> others;
      if (strangers) {
        others = {dialHere(door->port()), dialHere(door->port())};
        const uint32_t wrong = door->key() + 1;
        if (::write(others[1], &wrong, sizeof wrong) != sizeof wrong) return;
      }
      answer(fd, message, bytesOf("{\"layers\":[1,2],\"pages\":8,\"share_port\":" + std::to_string(door->port()) +
                                  ",\"share_key\":" + std::to_string(door->key()) + "}"));
      if (opens) second = door->accept(10);
      else door.reset();
      for (const int other : others) {
        uint32_t told = 0;
        expect(::recv(other, &told, sizeof told, 0) <= 0, "a stranger at the door is told nothing");
        ::close(other);
      }
      receive(fd, &message);
      ::close(fd);
    });
    {
      SocketRemote remote;
      expect(remote.open("127.0.0.1", port, {"d", {1, 2}, 0, 1, 11776}).empty(), "a head that shares is served");
      const int first = remote.takeShareConnection();
      expect((first >= 0) == opens, opens ? "the head has its second connection" : "a shut door leaves the head without one");
      expect(remote.takeShareConnection() < 0, "which it gives away once");
      if (first >= 0) {
        for (int wait = 0; second < 0 && wait < 200; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        uint32_t word = 7, got = 0;
        expect(second >= 0 && ::write(first, &word, sizeof word) == sizeof word &&
                   split::readExact(second, &got, sizeof got) && got == word,
               "both ends of the second connection are the split's Macs");
        ::close(first);
      }
    }
    stage.join();
    if (second >= 0) ::close(second);
  }
  ::close(listener);
}

// A head's connection: again where the stage's first listener drops its hello,
// as a stage's server does before its engine listens; a refusal ends it.
void opens() {
  const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  socklen_t length = sizeof address;
  if (listener < 0 || ::bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof address) != 0 ||
      ::listen(listener, 1) != 0 || ::getsockname(listener, reinterpret_cast<sockaddr *>(&address), &length) != 0)
    throw std::runtime_error("no listener");
  std::vector<std::string> asked;
  std::thread server([listener, &asked] {
    for (int head = 0; head < 4; ++head) {
      const int fd = ::accept(listener, nullptr, nullptr);
      Message message;
      if (receive(fd, &message) && message.header.op == split::kHello) {
        asked.emplace_back(message.payload.begin(), message.payload.end());
        if (head == 1) answer(fd, message, bytesOf("{\"layers\": [1, 2], \"pages\": 640}"));
        if (head == 1 && receive(fd, &message)) answer(fd, message);
        if (head == 2) refuse(fd, message, "{\"error\": \"another model\"}");
        if (head == 3) answer(fd, message, bytesOf("{\"layers\": [1, 2]}"));
      }
      ::close(fd);
    }
  });
  const std::string port = std::to_string(ntohs(address.sin_port));
  {
    SocketRemote remote;
    expect(remote.open("127.0.0.1", port, {"d1", {1, 2}}).empty(), "a head whose hello was dropped comes back");
    expect(remote.pages() == 640, "it knows the pages its stage holds");
    expect(remote.rewind(1, 0) && !remote.isLost(), "and has a link");
  }
  SocketRemote remote;
  expect(remote.open("127.0.0.1", port, {"d2", {1, 2}, 524288, 18}).ends_with("another model") && remote.refused(),
         "a refused hello says why");
  expect(!SocketRemote{}.open("127.0.0.1", port, {"d2", {1, 2}}).empty(), "a stage that names no pages is refused");
  ::close(listener);
  server.join();
  expect(asked == std::vector<std::string>{"{\"proto\":10,\"model\":\"d1\",\"yarn\":0,\"units\":1,\"share\":0,\"layers\":[1,2]}",
                                           "{\"proto\":10,\"model\":\"d1\",\"yarn\":0,\"units\":1,\"share\":0,\"layers\":[1,2]}",
                                           "{\"proto\":10,\"model\":\"d2\",\"yarn\":524288,\"units\":18,\"share\":0,\"layers\":[1,2]}",
                                           "{\"proto\":10,\"model\":\"d2\",\"yarn\":0,\"units\":1,\"share\":0,\"layers\":[1,2]}"},
         "a hello names the wire's version, the model, its RoPE and the stage's layers");
}

// What the stage reads of a hello, whichever end's JSON writer wrote it.
void hellos() {
  const split::Hello python("{\"proto\": 8, \"model\": \"ab\", \"yarn\": 7, \"layers\": [20, 40], \"head\": \"x\"}");
  expect(python.number("proto") == 8U && python.text("model") == "ab" && python.number("yarn") == 7U &&
             python.layers() == std::pair(20U, 40U) && !python.query(),
         "a hello's values are read past its spaces");
  const split::Hello query("{\"proto\":8,\"query\":true}");
  expect(query.query() && query.text("model").empty() && !query.number("yarn") && !query.layers(),
         "a query names no layers");
  for (const char *broken : {"", "{", "{\"layers\":[1", "{\"layers\":[1,]}", "{\"layers\":3}", "{\"model\":\"ab"})
    expect(!split::Hello(broken).layers() && !split::Hello(broken).number("proto"), "a broken hello has no values");
}

void passes() {
  Link link([](int fd) {
    Message message;
    while (receive(fd, &message)) {
      // The state after the stage's layers of the rows read back.
      const size_t rows = size_t(message.header.rows);
      std::vector<uint8_t> back;
      if (rows) back.assign(size_t(message.header.back) * (message.payload.size() / rows), 7);
      if (!answer(fd, message, back)) return;
    }
  });
  std::vector<uint8_t> stream(16, 1);
  expect(link->pass(passOf(stream, 2)), "a pass over a live stage returns true");
  expect(stream == std::vector<uint8_t>(16, 7), "the stage's rows come back into the buffer");
  std::vector<uint8_t> chunk(12, 1);
  expect(link->pass(passOf(chunk, 4, split::kPrefill, 1)), "a pass that reads one row back runs");
  expect(chunk == std::vector<uint8_t>{1, 1, 1, 1, 1, 1, 1, 1, 1, 7, 7, 7}, "only its last rows are written");
  expect(link->rewind(1, 4096), "an answered control message succeeds");
  expect(link->lost().empty() && !link->isLost(), "a live stage is not lost");
}

// A decode step's layout follows its rows.
void layouts() {
  Message step;
  Link link([&step](int fd) {
    if (receive(fd, &step)) answer(fd, step, std::vector<uint8_t>(8, 7));
  });
  std::vector<uint8_t> stream{1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<uint8_t, 4> layout{9, 10, 11, 12};
  RemotePass pass = passOf(stream, 2);
  pass.pos = 40, pass.laneCap = 4, pass.lanes = 1, pass.layout = layout;
  expect(link->pass(pass), "a decode step runs");
  link.finish();
  expect(step.payload == std::vector<uint8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12} && step.header.a == 4 &&
             step.header.b == 1 && step.header.pos == 40 && step.header.back == 2 && step.header.pad[0] == 0,
         "a step carries its rows, then its layout");
}

// A stage that answers out of turn, too much or not at all is lost: nothing it
// sends after that is read as rows.
void badAnswers() {
  std::vector<uint8_t> stream(8, 1);
  {
    Link link([](int fd) {
      Message message;
      if (!receive(fd, &message)) return;
      ++message.header.id;
      answer(fd, message, std::vector<uint8_t>(8, 7));
    });
    expect(!link->pass(passOf(stream, 2)) && link->isLost(), "an answer to another message loses the link");
    expect(stream == std::vector<uint8_t>(8, 1), "its rows are not taken");
  }
  {
    Link link([](int fd) {
      Message message;
      if (receive(fd, &message)) answer(fd, message, std::vector<uint8_t>(9, 7));
    });
    expect(!link->pass(passOf(stream, 2)) && link->isLost(), "an answer of another size loses the link");
  }
  {
    std::atomic<bool> left{false};
    Link link([&left](int fd) {
      Message message;
      if (!receive(fd, &message)) return;
      message.header.bytes = split::kMostPayloadBytes + 1;
      ::write(fd, &message.header, sizeof message.header);
      // The head leaves at the header: it waits for none of the payload.
      expect(!receive(fd, &message), "the head sends nothing more");
      left = true;
    });
    const auto begun = std::chrono::steady_clock::now();
    expect(!link->rewind(1, 0) && link->isLost(), "an answer larger than any message loses the link");
    expect(std::chrono::steady_clock::now() - begun < std::chrono::seconds(5) && !left, "without its payload");
  }
  {
    Link link([](int fd) {
      Message message;
      receive(fd, &message);
    });
    expect(!link->pass(passOf(stream, 2)), "a pass whose stage goes away does not run");
    expect(!link->lost().empty() && !link->pass(passOf(stream, 2)), "a lost link stays lost");
    expect(link->ended(), "its stage went away");
  }
}

// No answer follows a commit: the head builds its next step meanwhile, which a
// stage that failed the commit refuses, with the commit's reason.
void commits() {
  Message commit;
  Link link([&commit](int fd) {
    Message message;
    if (receive(fd, &commit) && receive(fd, &message)) refuse(fd, message, "no lane to commit");
  });
  const std::array<uint32_t, 2> paths{3, 1};
  link->commit(paths);
  expect(link->lost().empty(), "a commit waits for no answer");
  std::vector<uint8_t> stream(4, 0);
  expect(!link->pass(passOf(stream, 2)), "the pass after a commit that failed does not run");
  expect(link->lost().find("no lane to commit") != std::string::npos, "and the link says why");
  expect(!link->ended(), "its stage is there still");
  link.finish();
  expect(commit.header.op == split::kCommit && split::isNote(commit.header.op) &&
             commit.words() == std::vector<uint32_t>{3, 1},
         "a commit is a note of its lanes' rows");
}

// A head that gives its stage up does not wait for the pass under way, whose
// stage says nothing: the pass ends, lost as one whose connection ended.
void abandons() {
  Link link([](int fd) {
    Message message;
    while (receive(fd, &message)) {}
  });
  std::vector<uint8_t> stream(4, 0);
  std::atomic<bool> passed{true};
  std::thread pass([&] { passed = link->pass(passOf(stream, 2)); });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const auto start = std::chrono::steady_clock::now();
  link->abandon("fell out of step");
  pass.join();
  expect(std::chrono::steady_clock::now() - start < std::chrono::seconds(2) && !passed,
         "a pass that waits ends as its stage is given up");
  expect(link->isLost() && link->ended() && !link->lost().empty(), "and the stage is lost, as one that went away");
}

// Quiet prompt chunks are posted without waiting: the stage reads both before
// it answers either, so a head that waited for the first answer would hang, the
// payloads being larger than the socket's buffer.
void quietChunks() {
  std::vector<uint8_t> chunk(size_t{1} << 20, 1), step(16, 0);
  const std::vector<uint8_t> sent = chunk;
  bool flagged = true, whole = true;
  Link link([&](int fd) {
    std::array<Message, 2> quiet;
    for (Message &message : quiet) {
      if (!receive(fd, &message)) return;
      flagged = flagged && message.header.op == split::kPrefill && (message.header.flags & split::kQuiet) &&
                message.header.back == 0;
      whole = whole && message.payload == sent;
    }
    for (const Message &message : quiet)
      if (!answer(fd, message)) return;
    Message message;
    if (receive(fd, &message)) answer(fd, message, std::vector<uint8_t>(16, 7));
  });
  expect(link->post(passOf(chunk, 4, split::kPrefill, 0)), "the first quiet chunk is posted");
  expect(link->post(passOf(chunk, 4, split::kPrefill, 0)), "the second quiet chunk is posted");
  expect(link->pass(passOf(step, 2)), "a pass after quiet chunks runs");
  expect(step == std::vector<uint8_t>(16, 7) && chunk == sent, "only the pass's own rows come back");
  expect(link->lost().empty(), "quiet chunks do not lose the link");
  link.finish();
  expect(flagged, "each quiet chunk is a prompt chunk flagged quiet");
  expect(whole, "each quiet chunk carries the caller's rows");
}

// The head runs at most one chunk ahead: a third quiet chunk waits for the
// first answer.
void quietBound() {
  std::atomic<bool> started{false}, posted{false}, early{false};
  Link link([&](int fd) {
    Message first, second, third;
    if (!receive(fd, &first) || !receive(fd, &second)) return;
    while (!started) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    early = posted.load();
    if (!answer(fd, first) || !receive(fd, &third) || !answer(fd, second) || !answer(fd, third)) return;
    if (receive(fd, &first)) answer(fd, first);
  });
  std::vector<uint8_t> chunk(16, 1);
  const auto post = [&] { return link->post(passOf(chunk, 2, split::kPrefill, 0)); };
  expect(post() && post(), "two quiet chunks are posted");
  std::thread third([&] {
    started = true;
    posted = post();
  });
  third.join();
  expect(posted, "the third quiet chunk is posted once an answer is read");
  expect(link->rewind(1, 0), "a control message after quiet chunks is answered");
  expect(!early, "the third quiet chunk waits for the first answer");
}

void quietFailure() {
  Link link([](int fd) {
    Message message;
    if (receive(fd, &message)) refuse(fd, message, "no pages left");
  });
  std::vector<uint8_t> stream(16, 1);
  expect(link->post(passOf(stream, 2, split::kPrefill, 0)), "a quiet chunk is posted before its failure");
  expect(!link->pass(passOf(stream, 2)), "a pass after a failed quiet chunk does not run");
  expect(link->lost().find("no pages left") != std::string::npos,
         "a quiet chunk's failure loses the link, with the stage's reason");
}

// Quiet chunks' captures come with the prompt's next pass, before its own, each
// into its chunk's rows and slot. `lastSpans` are the last chunk's: none where
// the draft reads no row of it, which holds back none of the earlier ones.
void quietCaptures(const std::vector<split::CaptureSpan> &lastSpans) {
  constexpr size_t kRow = 4, kSlots = 3, kRows = 6, kStream = 28;
  const std::vector<uint32_t> layers{20, 30}, slots{2, 0};
  // A chunk's spans, one of them of two rows, as a head's capture plan has.
  const std::vector<std::vector<split::CaptureSpan>> spans{{{5, 1, 2}}, {{0, 3, 1}, {7, 0, 1}}, lastSpans};
  bool asked = true;
  Link link([&](int fd) {
    std::vector<uint8_t> kept;
    uint8_t next = 1;
    for (size_t chunk = 0; chunk < spans.size(); ++chunk) {
      Message message;
      if (!receive(fd, &message)) return;
      std::vector<uint8_t> wanted(kStream, 1);
      if (!spans[chunk].empty()) {
        const auto append = [&wanted](const auto &items) {
          const auto bytes = std::as_bytes(std::span(items));
          for (const std::byte byte : bytes) wanted.push_back(uint8_t(byte));
        };
        append(layers);
        append(spans[chunk]);
      }
      const bool quiet = message.header.flags & split::kQuiet;
      asked = asked && message.payload == wanted && quiet == (chunk + 1 < spans.size()) &&
              message.header.pad[1] == spans[chunk].size() &&
              message.header.pad[0] == (spans[chunk].empty() ? 0 : layers.size());
      for (size_t layer = 0; layer < layers.size(); ++layer)
        for (const split::CaptureSpan &span : spans[chunk])
          for (uint32_t row = 0; row < span.rows; ++row, ++next) kept.insert(kept.end(), kRow, next);
      std::vector<uint8_t> back;
      if (!quiet) {
        back.assign(size_t(message.header.back) * kStream, 99);
        back.insert(back.end(), kept.begin(), kept.end());
      }
      if (!answer(fd, message, back)) return;
    }
  });
  std::vector<std::vector<uint8_t>> captured(spans.size(), std::vector<uint8_t>(kRows * kSlots * kRow, 0));
  std::vector<uint8_t> stream(kStream, 1);
  const auto chunk = [&](size_t index, int back) {
    RemotePass pass = passOf(stream, 1, split::kPrefill, back);
    pass.pos = int(index);
    pass.captures = {layers, slots, spans[index], captured[index].data(), kRow, kSlots * kRow};
    return pass;
  };
  for (size_t index = 0; index + 1 < spans.size(); ++index)
    expect(link->post(chunk(index, 0)), "a quiet chunk with captures is posted");
  expect(link->pass(chunk(spans.size() - 1, 1)), "the prompt's last chunk brings every chunk's captures");
  link.finish();
  expect(asked, "each chunk names its capture layers and spans");
  expect(stream == std::vector<uint8_t>(kStream, 99), "the last chunk's rows come back");
  uint8_t next = 1;
  std::vector<std::vector<uint8_t>> wanted(spans.size(), std::vector<uint8_t>(kRows * kSlots * kRow, 0));
  for (size_t index = 0; index < spans.size(); ++index)
    for (const uint32_t slot : slots)
      for (const split::CaptureSpan &span : spans[index])
        for (uint32_t row = 0; row < span.rows; ++row, ++next)
          std::fill_n(wanted[index].begin() + long(((span.dest + row) * kSlots + slot) * kRow), kRow, next);
  expect(captured == wanted, "each capture lands in its chunk's row and slot, and nothing else is written");
}

// The head's pages, images and states: what a sequence holds goes as what
// changed of it, what the engine thread leaves goes out before the next
// message, and a state the stage does not hold is refused without losing the
// link.
void notes() {
  std::vector<Message> seen;
  Link link([&seen](int fd) {
    Message message;
    while (receive(fd, &message)) {
      seen.push_back(message);
      if (split::isNote(message.header.op)) continue;
      if (!answer(fd, message, {}, message.header.a == 9 ? split::kFail : 0)) return;
    }
  });
  const std::vector<uint32_t> first{5, 6, 7}, second{5, 6, 9, 10};
  link->table(2, 0, first, true);
  link->table(2, 0, first, true);
  const std::array<uint32_t, 2> cleared{9, 10};
  link->cleared(cleared);
  const std::array<splash::kv::PageCopy, 1> copies{{{3, 4}}};
  link->copied(copies);
  link->table(2, 0, second, true);
  link->table(1, 0, first, false);
  link->table(1, 2, second, true);
  link->released(64, 32);
  link->table(1, 0, first, false);
  uint32_t id = 0;
  {
    const splash::model::StageState state(link.shared());
    id = state.id();
    link->save(2, id, 96);
    expect(link->restore(2, id, 96), "a state the stage holds is restored");
  }
  expect(!link->restore(2, 9, 96), "a state the stage does not hold is refused");
  const std::array<split::ImageRows, 1> images{{{12, 64, 16, 16, 2}}};
  link->images(1, {});
  link->images(1, images);
  link->images(1, images);
  link->images(1, {});
  expect(link->rewind(1, 96), "a sequence goes back");
  expect(link->lost().empty(), "a refused restore does not lose the link");
  link.finish();
  const auto is = [&](size_t at, uint16_t op, int seq, int pos, int a, const std::vector<uint32_t> &words) {
    return at < seen.size() && seen[at].header.op == op && (seq < 0 || seen[at].header.seq == seq) &&
           seen[at].header.pos == pos && seen[at].header.a == a && seen[at].words() == words;
  };
  expect(seen.size() == 15, "what a sequence holds is not sent again unchanged");
  expect(is(0, split::kPages, 2, 0, 1, {5, 6, 7}), "a sequence's first page list goes whole");
  expect(is(1, split::kCleared, -1, 0, 0, {9, 10}) && is(2, split::kCopied, -1, 0, 0, {3, 4}),
         "what the engine left goes out first, in order");
  expect(is(3, split::kPages, 2, 2, 1, {9, 10}), "a changed page list goes from its first change");
  expect(is(4, split::kPages, 1, 0, 0, {5, 6, 7}), "each sequence has its own page list");
  expect(is(5, split::kPages, 1, 0, 1, {5, 6, 9, 10}) && seen[5].header.b == 2 && seen[4].header.b == 0,
         "a sequence's window pages are lists of their own");
  expect(is(6, split::kReleased, -1, 64, 32, {}), "released pages are named by their run");
  expect(is(7, split::kPages, 1, 0, 0, {5, 6, 7}), "after a release the same page list goes again, whole");
  expect(is(8, split::kSave, 2, 96, int(id), {}) && is(9, split::kRestore, 2, 96, int(id), {}),
         "a state is saved and restored by its id and position");
  expect(is(10, split::kDropState, -1, 0, int(id), {}), "a state goes with the head's");
  expect(is(12, split::kImages, 1, 0, 0, {12, 64, 16, 16, 2}) && is(13, split::kImages, 1, 0, 0, {}),
         "a sequence's images go as they change, and go away");
  expect(is(14, split::kRewind, 1, 96, 0, {}), "a rewind names its sequence and position");
}

// What a stage's pages hold: rows written at their own place in a prompt.
void stagePages() {
  splash::model::StagePages pages(8);
  const std::vector<uint32_t> table{3, 1, 5};
  pages.wrote(table, 0, 70);
  expect(pages.missing(table, 70).empty(), "written rows are held");
  expect(!pages.missing(table, 71).empty(), "a row past them is not");
  expect(!pages.missing(std::vector<uint32_t>{1, 3}, 64).empty(), "a page of another block is not the block's");
  expect(!pages.missing(std::vector<uint32_t>{3}, 64).empty(), "a page list that ends short holds no more");
  pages.wrote(std::vector<uint32_t>{3, 1, 7}, 64, 70, 1);
  expect(pages.missing(std::vector<uint32_t>{splash::kv::kAbsentPage, splash::kv::kAbsentPage, 7}, 70, 64, 1).empty(),
         "a window's pages are held from its first row");
  expect(!pages.missing(std::vector<uint32_t>{3, 1, 7}, 70).empty(), "a window page is not its block's base page");
  expect(!pages.missing(std::vector<uint32_t>{splash::kv::kAbsentPage, 1, 5}, 70).empty(),
         "a page the head let go of is missing");
  pages.copied({5, 6});
  expect(pages.missing(std::vector<uint32_t>{3, 1, 6}, 70).empty(), "a copied page holds what its source held");
  pages.cleared(1);
  expect(!pages.missing(table, 64).empty(), "a cleared page holds nothing");
  pages.wrote(table, 32, 64);
  expect(pages.missing(table, 70).empty(), "a page written again holds its rows");
  pages.released(3, 1);
  expect(!pages.missing(table, 32).empty() && !pages.anyHeld(2, 2) && pages.anyHeld(4, 2),
         "a released page is nobody's");
  bool refused = false;
  try {
    pages.hold(8);
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  expect(refused, "a page past the stage's pool is refused");
}

// A NemoChonk's head: its notes go out before the next plan in the order left,
// a plan names the pages that changed since the lane's last, and its rows bring
// back the last readouts.
void nemoLink() {
  using splash::model::NemoStageLink;
  std::array<int, 2> fds{};
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds.data()) != 0) throw std::runtime_error("no socket pair");
  std::vector<Message> seen;
  std::thread stage([&seen, fd = fds[1]] {
    for (Message m; receive(fd, &m);) {
      seen.push_back(m);
      if (m.header.op == split::kNemoRows) answer(fd, m, bytesOf(std::string(size_t(m.header.back) * 4, 'r')));
      if (m.header.op == split::kNemoImage) refuse(fd, m, "no tower");
    }
    ::close(fd);
  });
  {
    const auto link = std::make_shared<NemoStageLink>(std::make_unique<SocketRemote>(fds[0]));
    std::vector<uint32_t> pages{5, 6, 7};
    link->reset(1);
    link->plan(std::vector<NemoStageLink::Lane>{{1, 0, 3, false, std::span(pages).first(2)}}, true);
    std::vector<uint8_t> streams(12, 's'), readouts(12, '-');
    const auto run = [&](uint32_t rows, uint32_t back) {
      return link->send(rows, back, std::span(streams).first(size_t{rows} * 4)) &&
             link->await(rows, back, readouts.data(), 4);
    };
    expect(run(3, 1) && std::string(readouts.begin(), readouts.end()) == "--------rrrr",
           "a NemoChonk's stage answers with the last readouts, in their places");
    auto state = link->capture(1);
    const uint32_t id = state->id();
    link->restore(2, id, 3);
    state.reset();
    link->copied(6, 9);
    pages[1] = 9;
    link->plan(std::vector<NemoStageLink::Lane>{{1, 3, 2, true, pages}, {2, 3, 1, false, std::span(pages).first(1)}}, false);
    expect(run(3, 3), "a step's every readout comes back");
    link->commit(1, 2);
    link->cleared(4);
    link->plan(std::vector<NemoStageLink::Lane>{{1, 5, 1, false, pages}}, false);
    expect(run(1, 0), "a pass whose readouts nothing reads");
    expect(!link->encode(2, 4, streams, readouts) && link->isLost() && !link->ended() &&
               link->lost() == "the stage refused the pass: no tower",
           "a message the stage refuses loses it, and says why");
    expect(!run(1, 1), "a lost stage runs nothing");
  }
  stage.join();
  const std::vector<uint16_t> ops{split::kNemoReset, split::kNemoPlan, split::kNemoRows, split::kNemoCapture,
                                  split::kNemoRestore, split::kNemoDrop, split::kNemoCopied, split::kNemoPlan,
                                  split::kNemoRows, split::kNemoCommit, split::kNemoCleared, split::kNemoPlan,
                                  split::kNemoRows, split::kNemoImage};
  std::vector<uint16_t> got;
  for (const Message &m : seen) got.push_back(m.header.op);
  expect(got == ops, "notes go out before the next plan, in the order they were left");
  if (got != ops) return;
  expect(seen[1].header.a == 1 && seen[1].header.rows == 3 &&
             seen[1].words() == std::vector<uint32_t>{1, 0, 3, 0, 0, 2, 5, 6},
         "a lane's first plan names its every page");
  expect(seen[2].header.rows == 3 && seen[2].header.back == 1 && seen[2].payload.size() == 12, "a plan's rows follow it");
  expect(seen[4].header.seq == 2 && seen[4].header.pos == 3 && seen[4].header.a == seen[3].header.a &&
             seen[5].header.a == seen[3].header.a,
         "a state goes back in by the id it was kept as");
  expect(seen[7].header.a == 0 && seen[7].header.b == 2 && seen[7].header.rows == 3 &&
             seen[7].words() == std::vector<uint32_t>{1, 3, 2, 1, 1, 2, 2, 3, 1, 0, 0, 1, 9, 7, 5},
         "a later plan names the pages that changed");
  expect(seen[9].header.seq == 1 && seen[9].header.a == 2, "a commit keeps the rows accepted");
  expect(seen[11].words() == std::vector<uint32_t>{1, 5, 1, 0, 3, 0}, "a plan of the same pages names none");
}

} // namespace

int main() {
  opens();
  shares();
  passes();
  layouts();
  badAnswers();
  commits();
  abandons();
  hellos();
  quietChunks();
  quietBound();
  quietFailure();
  quietCaptures({{2, 4, 1}});
  quietCaptures({});
  notes();
  stagePages();
  nemoLink();
  // server/stage.py's PROTO, which its own test holds to this.
  expect(split::kWireProto == 10, "the C++ split wire is protocol 10");
  if (failures == 0) std::printf("split-remote: PASS\n");
  return failures == 0 ? 0 : 1;
}
