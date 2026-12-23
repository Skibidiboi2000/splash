// The split's Remote over a socket pair, with a thread answering as a stage
// does: a pass's rows go out and the stage's come back into the same buffers,
// and a stage that goes away loses the link.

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
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

// A stage at one end of a socket pair: reads messages and answers them.
void stage(int fd, std::atomic<bool> *stop) {
  while (!*stop) {
    splash::model::split::Header h;
    if (!splash::model::split::readHeader(fd, &h)) return;
    std::vector<uint8_t> rows(h.bytes);
    if (h.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
    if (splash::model::split::isPass(h.op)) {
      // The state after the stage's layers: every byte changed to 7.
      for (uint8_t &b : rows) b = 7;
      splash::model::split::writeMessage(fd, h, rows.data(), rows.size());
    } else {
      h.seq = 42;
      splash::model::split::writeMessage(fd, h, nullptr, 0);
    }
  }
}

// A listener on 127.0.0.1, its port; a thread accepts one connection and
// runs `stage` on it (what the engine's own connect reaches).
int listen_local(uint16_t *port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = 0;
  socklen_t length = sizeof address;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof address) != 0 || ::listen(fd, 1) != 0 ||
      ::getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) != 0) {
    ::close(fd);
    return -1;
  }
  *port = ntohs(address.sin_port);
  return fd;
}

} // namespace

int main() {
  // The engine's own connection: SocketRemote::connect to a stage's TCP port.
  {
    uint16_t port = 0;
    const int listener = listen_local(&port);
    if (listener < 0) return 1;
    std::thread server([listener] {
      const int fd = ::accept(listener, nullptr, nullptr);
      if (fd >= 0) {
        // One message: newSeq.
        for (int i = 0; i < 1; ++i) {
          splash::model::split::Header h;
          if (!splash::model::split::readHeader(fd, &h)) break;
          h.seq = 42;
          splash::model::split::writeMessage(fd, h, nullptr, 0);
        }
      }
      ::close(fd);
    });
    splash::model::SocketRemote remote;
    expect(remote.connect("127.0.0.1", std::to_string(port)).empty(), "connect reaches a listening stage");
    const int answer = remote.newSeq(8);
    expect(answer == 42, "a message over the engine's own connection is answered");
    ::close(listener);
    server.join();
  }
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  std::atomic<bool> stop{false};
  std::thread server(stage, fds[1], &stop);
  {
    splash::model::SocketRemote remote(fds[0]);
    // A pass of 2 rows: x 8 bytes, y 4 and inj 2 a row.
    std::vector<uint8_t> x(16, 1), y(8, 2), inj(4, 3);
    const bool ran = remote.pass(splash::model::split::kStep, /*seq=*/1, /*pos=*/0, /*rows=*/2,
                                 /*n_pend=*/0, /*lane_cap=*/2, /*lanes=*/1, /*layout=*/nullptr, /*layout_bytes=*/0,
                                 x.data(), y.data(), inj.data(), x.size(), y.size(), inj.size(),
                                 /*capture_layers=*/{}, /*capture_slots=*/{}, /*capture_spans=*/{},
                                 /*captures=*/nullptr, /*capture_row=*/0, /*captures_row_width=*/0);
    expect(ran, "a pass over a live stage returns true");
    expect(x[0] == 7 && y[0] == 7 && inj[0] == 7, "the stage's rows come back into the buffers");
    expect(remote.newSeq(4096) == 42, "a control message carries its answer");
    expect(remote.lost().empty(), "a live stage is not lost");
  }
  stop = true;
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  server.join();
  ::close(fds[1]);

  // A stage that fails a commit has KV and state the head's next step must
  // not build on: the commit's reason is the link's, and a pass after it fails.
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  std::thread refusing([fd = fds[1]] {
    splash::model::split::Header h;
    if (!splash::model::split::readHeader(fd, &h)) return;
    std::vector<uint8_t> rows(size_t(h.bytes));
    if (h.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
    const std::string why = "no lane to commit";
    h.flags = splash::model::split::kFail;
    splash::model::split::writeMessage(fd, h, why.data(), why.size());
  });
  {
    splash::model::SocketRemote remote(fds[0]);
    const std::array<uint32_t, 2> paths{3, 1};
    expect(remote.lost().empty(), "a link is not lost before its commit");
    remote.commit(paths);
    expect(remote.lost().find("no lane to commit") != std::string::npos,
           "a commit the stage failed loses the link, with the stage's reason");
    std::vector<uint8_t> x(4, 0), y(4, 0), inj(4, 0);
    expect(!remote.pass(splash::model::split::kStep, 1, 0, 2, 0, 2, 1, nullptr, 0, x.data(), y.data(), inj.data(),
                        x.size(), y.size(), inj.size(), {}, {}, {}, nullptr, 0, 0),
           "a pass over a link whose commit failed does not run");
  }
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  refusing.join();
  ::close(fds[1]);

  // Quiet prompt chunks are posted without waiting: the stage reads both
  // before it answers either, so a head that waited for the first answer would
  // hang, the payloads being larger than the socket's buffer.
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  {
    std::vector<uint8_t> x(1u << 20, 1), y(64, 2), inj(32, 3);
    bool quietFlags = true, payloadsMatch = true;
    std::thread server([fd = fds[1], &quietFlags, &payloadsMatch, &x, &y, &inj] {
      std::array<splash::model::split::Header, 2> quiet{};
      std::vector<uint8_t> expected = x;
      expected.insert(expected.end(), y.begin(), y.end());
      expected.insert(expected.end(), inj.begin(), inj.end());
      for (splash::model::split::Header &h : quiet) {
        if (!splash::model::split::readHeader(fd, &h)) return;
        quietFlags = quietFlags && h.op == splash::model::split::kPrefill &&
                     (h.flags & splash::model::split::kQuiet) != 0;
        std::vector<uint8_t> rows(size_t(h.bytes));
        if (h.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
        payloadsMatch = payloadsMatch && rows == expected;
      }
      for (splash::model::split::Header &h : quiet) {
        h.flags = 0;
        h.bytes = 0;
        if (!splash::model::split::writeMessage(fd, h, nullptr, 0)) return;
      }
      splash::model::split::Header h;
      if (!splash::model::split::readHeader(fd, &h)) return;
      std::vector<uint8_t> rows(size_t(h.bytes));
      if (h.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
      rows.assign(rows.size(), 7);
      splash::model::split::writeMessage(fd, h, rows.data(), rows.size());
    });
    splash::model::SocketRemote remote(fds[0]);
    expect(remote.postChunk(3, 5, 1, x.data(), y.data(), inj.data(), x.size(), y.size(), inj.size(), {},
                                {}, {}, nullptr, 0, 0),
           "the first quiet chunk is posted");
    expect(remote.postChunk(3, 6, 1, x.data(), y.data(), inj.data(), x.size(), y.size(), inj.size(), {},
                                {}, {}, nullptr, 0, 0),
           "the second quiet chunk is posted");
    std::vector<uint8_t> px(16, 0), py(8, 0), pinj(4, 0);
    expect(remote.pass(splash::model::split::kStep, 1, 0, 2, 0, 2, 1, nullptr, 0, px.data(), py.data(), pinj.data(),
                       px.size(), py.size(), pinj.size(), {}, {}, {}, nullptr, 0, 0),
           "a pass after quiet chunks runs");
    expect(px[0] == 7 && py[0] == 7 && pinj[0] == 7, "the pass's own rows come back");
    expect(remote.lost().empty(), "quiet chunks do not lose the link");
    server.join();
    expect(quietFlags, "each quiet chunk is a prompt chunk flagged quiet");
    expect(payloadsMatch, "each quiet chunk carries the caller's rows");
  }
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  ::close(fds[1]);

  // The head runs at most one chunk ahead: a third quiet chunk waits for the
  // first answer.
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  {
    std::atomic<bool> thirdStarted{false}, thirdPosted{false}, thirdEarly{false};
    std::thread server([fd = fds[1], &thirdStarted, &thirdPosted, &thirdEarly] {
      splash::model::split::Header first, second;
      std::vector<uint8_t> rows;
      if (!splash::model::split::readHeader(fd, &first)) return;
      rows.resize(size_t(first.bytes));
      if (first.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
      if (!splash::model::split::readHeader(fd, &second)) return;
      rows.resize(size_t(second.bytes));
      if (second.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
      while (!thirdStarted) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      thirdEarly = thirdPosted.load();
      first.flags = 0;
      first.bytes = 0;
      if (!splash::model::split::writeMessage(fd, first, nullptr, 0)) return;
      splash::model::split::Header third;
      if (!splash::model::split::readHeader(fd, &third)) return;
      rows.resize(size_t(third.bytes));
      if (third.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
      for (splash::model::split::Header *h : {&second, &third}) {
        h->flags = 0;
        h->bytes = 0;
        if (!splash::model::split::writeMessage(fd, *h, nullptr, 0)) return;
      }
      splash::model::split::Header h;
      if (!splash::model::split::readHeader(fd, &h)) return;
      h.seq = 42;
      splash::model::split::writeMessage(fd, h, nullptr, 0);
    });
    splash::model::SocketRemote remote(fds[0]);
    std::vector<uint8_t> x(16, 1), y(8, 2), inj(4, 3);
    const auto post = [&] {
      return remote.postChunk(1, 0, 2, x.data(), y.data(), inj.data(), x.size(), y.size(), inj.size(), {},
                                {}, {}, nullptr, 0, 0);
    };
    expect(post(), "the first quiet chunk of a bounded pair is posted");
    expect(post(), "the second quiet chunk of a bounded pair is posted");
    std::thread third([&] {
      thirdStarted = true;
      thirdPosted = post();
    });
    third.join();
    expect(thirdPosted, "the third quiet chunk is posted once an answer is read");
    expect(remote.newSeq(8) == 42, "a control message after quiet chunks is answered");
    server.join();
    expect(!thirdEarly, "the third quiet chunk waits for the first answer");
  }
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  ::close(fds[1]);

  // A quiet chunk the stage fails is found by the next pass.
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  std::thread failing([fd = fds[1]] {
    splash::model::split::Header h;
    if (!splash::model::split::readHeader(fd, &h)) return;
    std::vector<uint8_t> rows(size_t(h.bytes));
    if (h.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
    const std::string why = "no pages left";
    h.flags = splash::model::split::kFail;
    splash::model::split::writeMessage(fd, h, why.data(), why.size());
  });
  {
    splash::model::SocketRemote remote(fds[0]);
    std::vector<uint8_t> x(16, 1), y(8, 2), inj(4, 3);
    expect(remote.postChunk(1, 0, 2, x.data(), y.data(), inj.data(), x.size(), y.size(), inj.size(), {},
                                {}, {}, nullptr, 0, 0),
           "a quiet chunk is posted before its failure");
    std::vector<uint8_t> px(16, 0), py(8, 0), pinj(4, 0);
    expect(!remote.pass(splash::model::split::kStep, 1, 0, 2, 0, 2, 1, nullptr, 0, px.data(), py.data(),
                        pinj.data(), px.size(), py.size(), pinj.size(), {}, {}, {}, nullptr, 0, 0),
           "a pass after a failed quiet chunk does not run");
    expect(remote.lost().find("no pages left") != std::string::npos,
           "a quiet chunk's failure loses the link, with the stage's reason");
  }
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  failing.join();
  ::close(fds[1]);

  // Quiet chunks' captures come with the prompt's next pass, before its own,
  // each into its chunk's rows and slot.
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  {
    namespace split = splash::model::split;
    constexpr size_t kRow = 4, kSlots = 3, kRows = 6;
    const std::vector<uint32_t> layers{20, 30}, slots{2, 0};
    // A chunk's spans, one of them of two rows, as a head's capture plan has.
    const std::vector<std::vector<split::CaptureSpan>> spans{{{5, 1, 2}}, {{0, 3, 1}, {7, 0, 1}}, {{2, 4, 1}}};
    bool asked = true;
    std::thread server([fd = fds[1], &asked, &spans, &layers] {
      std::vector<uint8_t> kept;
      uint8_t next = 1;
      for (size_t chunk = 0; chunk < spans.size(); ++chunk) {
        split::Header h;
        if (!split::readHeader(fd, &h)) return;
        std::vector<uint8_t> rows(size_t(h.bytes));
        if (!split::readExact(fd, rows.data(), rows.size())) return;
        const size_t tail = layers.size() * sizeof(uint32_t) + spans[chunk].size() * sizeof(split::CaptureSpan);
        asked = asked && h.pad[0] == layers.size() && h.pad[1] == spans[chunk].size() && rows.size() == 28 + tail &&
                !std::memcmp(rows.data() + 28, layers.data(), layers.size() * sizeof(uint32_t)) &&
                !std::memcmp(rows.data() + 28 + layers.size() * sizeof(uint32_t), spans[chunk].data(),
                             spans[chunk].size() * sizeof(split::CaptureSpan));
        for (size_t layer = 0; layer < layers.size(); ++layer)
          for (const split::CaptureSpan &span : spans[chunk])
            for (uint32_t row = 0; row < span.rows; ++row, ++next) kept.insert(kept.end(), kRow, next);
        const bool quiet = h.flags & split::kQuiet;
        asked = asked && quiet == (chunk + 1 < spans.size());
        h.flags = 0;
        std::vector<uint8_t> back(quiet ? 0 : 16, 99);
        if (!quiet) back.insert(back.end(), kept.begin(), kept.end());
        h.bytes = back.size();
        if (!split::writeMessage(fd, h, back.data(), back.size())) return;
      }
    });
    splash::model::SocketRemote remote(fds[0]);
    std::vector<uint8_t> x(16, 1), y(8, 2), inj(4, 3);
    std::vector<std::vector<uint8_t>> captured(spans.size(), std::vector<uint8_t>(kRows * kSlots * kRow, 0));
    for (size_t chunk = 0; chunk + 1 < spans.size(); ++chunk)
      expect(remote.postChunk(1, int(chunk), 1, x.data(), y.data(), inj.data(), x.size(), y.size(), inj.size(), layers,
                              slots, spans[chunk], captured[chunk].data(), kRow, kSlots * kRow),
             "a quiet chunk with captures is posted");
    expect(remote.pass(split::kPrefill, 1, 2, 1, 0, 0, 0, nullptr, 0, x.data(), y.data(), inj.data(), x.size(),
                       y.size(), inj.size(), layers, slots, spans.back(), captured.back().data(), kRow, kSlots * kRow),
           "the prompt's last chunk brings every chunk's captures");
    server.join();
    expect(asked, "each chunk names its capture layers and spans");
    expect(x == std::vector<uint8_t>(16, 99), "the last chunk's rows come back");
    uint8_t next = 1;
    std::vector<std::vector<uint8_t>> wanted(spans.size(), std::vector<uint8_t>(kRows * kSlots * kRow, 0));
    for (size_t chunk = 0; chunk < spans.size(); ++chunk)
      for (const uint32_t slot : slots)
        for (const split::CaptureSpan &span : spans[chunk])
          for (uint32_t row = 0; row < span.rows; ++row, ++next)
            std::fill_n(wanted[chunk].begin() + long(((span.dest + row) * kSlots + slot) * kRow), kRow, next);
    expect(captured == wanted, "each capture lands in its chunk's row and slot, and nothing else is written");
  }
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  ::close(fds[1]);

  // The head's pages and states: a sequence's page list goes as what changed of
  // it, what the engine thread leaves goes out before the next message, and a
  // state the stage does not hold is refused without losing the link.
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  {
    namespace split = splash::model::split;
    struct Seen final {
      split::Header header;
      std::vector<uint32_t> words;
    };
    std::vector<Seen> seen;
    std::thread server([fd = fds[1], &seen] {
      for (int answered = 0; answered < 2;) {
        Seen message;
        if (!split::readHeader(fd, &message.header)) return;
        message.words.resize(size_t(message.header.bytes) / sizeof(uint32_t));
        if (message.header.bytes && !split::readExact(fd, message.words.data(), size_t(message.header.bytes))) return;
        seen.push_back(message);
        if (split::isNote(message.header.op)) continue;
        split::Header answer = message.header;
        answer.flags = message.header.a == 9 ? split::kFail : 0;
        if (!split::writeMessage(fd, answer, nullptr, 0)) return;
        ++answered;
      }
    });
    auto remote = std::make_shared<splash::model::SocketRemote>(fds[0]);
    const std::vector<uint32_t> first{5, 6, 7}, second{5, 6, 9, 10};
    remote->table(2, 0, first, true);
    remote->table(2, 0, first, true);
    const std::array<uint32_t, 2> cleared{9, 10};
    remote->cleared(cleared);
    const std::array<splash::kv::PageCopy, 1> copies{{{3, 4}}};
    remote->copied(copies);
    remote->table(2, 0, second, true);
    remote->table(1, 0, first, false);
    remote->table(1, 2, second, true);
    remote->released(64, 32);
    remote->table(1, 0, first, false);
    uint32_t id = 0;
    {
      const splash::model::StageState state(remote);
      id = state.id();
      remote->save(2, id, 96);
      expect(remote->restore(2, id, 96), "a state the stage holds is restored");
    }
    expect(!remote->restore(2, 9, 96), "a state the stage does not hold is refused");
    expect(remote->lost().empty(), "a refused restore does not lose the link");
    server.join();
    const auto is = [&](size_t at, uint16_t op, int seq, int pos, int a, std::vector<uint32_t> words) {
      return at < seen.size() && seen[at].header.op == op && (seq < 0 || seen[at].header.seq == seq) &&
             seen[at].header.pos == pos && seen[at].header.a == a && seen[at].words == words;
    };
    expect(seen.size() == 12, "an unchanged page list is not sent again");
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
  }
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  ::close(fds[1]);

  // What a stage's pages hold: rows written at their own place in a prompt.
  {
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

  expect(splash::model::split::kWireProto == 7, "the C++ split wire is protocol 7");
  if (failures == 0) std::printf("split-remote: PASS\n");
  return failures == 0 ? 0 : 1;
}
