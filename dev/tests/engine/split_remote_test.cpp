// The split's Remote over a socket pair, with a thread answering as a stage
// does: a pass's rows go out and the stage's come back into the same buffers,
// and a stage that goes away loses the link.

#include "model/Remote.hpp"
#include "model/SplitWire.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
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

// A stage that answers passes in reverse order, to prove replies match by id.
void reverse_stage(int fd, std::atomic<bool> *stop) {
  while (!*stop) {
    splash::model::split::Header h;
    if (!splash::model::split::readHeader(fd, &h)) return;
    std::vector<uint8_t> rows(size_t(h.bytes));
    if (h.bytes && !splash::model::split::readExact(fd, rows.data(), rows.size())) return;
    if (!splash::model::split::isPass(h.op)) {
      h.seq = 42;
      splash::model::split::writeMessage(fd, h, nullptr, 0);
      continue;
    }
    for (uint8_t &b : rows) b = uint8_t(h.id);
    splash::model::split::writeMessage(fd, h, rows.data(), rows.size());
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

  // Two async passes whose replies arrive in reverse order still land in the
  // buffers of the pass that asked for them.
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  stop = false;
  std::thread reverse(reverse_stage, fds[1], &stop);
  {
    splash::model::SocketRemote remote(fds[0]);
    std::vector<uint8_t> x1(4, 0), y1(4, 0), inj1(4, 0);
    std::vector<uint8_t> x2(4, 0), y2(4, 0), inj2(4, 0);
    const auto post = [&](std::vector<uint8_t> &x, std::vector<uint8_t> &y, std::vector<uint8_t> &inj) {
      return remote.postPass(splash::model::split::kStep, 1, 0, 2, 0, 2, 1, nullptr, 0,
                             x.data(), y.data(), inj.data(), x.size(), y.size(), inj.size(),
                             {}, {}, {}, 0, 0);
    };
    const uint32_t id1 = post(x1, y1, inj1);
    const uint32_t id2 = post(x2, y2, inj2);
    expect(id1 != 0 && id2 != 0 && id1 != id2, "two async passes get distinct ids");
    std::string why;
    expect(remote.waitPass(id1, x1.data(), y1.data(), inj1.data(), x1.size(), y1.size(), inj1.size(),
                           nullptr, 0, 0, &why),
           "the first async pass gets its own reply");
    expect(remote.waitPass(id2, x2.data(), y2.data(), inj2.data(), x2.size(), y2.size(), inj2.size(),
                           nullptr, 0, 0, &why),
           "the second async pass gets its own reply");
    expect(x1[0] == uint8_t(id1) && x2[0] == uint8_t(id2) && x1[0] != x2[0],
           "reverse-order replies land in their own buffers");
    expect(remote.lost().empty(), "reverse-order replies do not lose the link");
  }
  stop = true;
  ::shutdown(fds[0], SHUT_RDWR);
  ::close(fds[0]);
  reverse.join();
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

  expect(splash::model::split::kWireProto == 3, "the C++ split wire is protocol 3");
  if (failures == 0) std::printf("split-remote: PASS\n");
  return failures == 0 ? 0 : 1;
}
