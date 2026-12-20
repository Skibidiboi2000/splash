// The split's Remote over a socket pair, with a thread answering as a stage
// does: a pass's rows go out and the stage's come back into the same buffers,
// and a stage that goes away loses the link.

#include "model/Remote.hpp"
#include "model/SplitWire.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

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

} // namespace

int main() {
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return 1;
  std::atomic<bool> stop{false};
  std::thread server(stage, fds[1], &stop);
  {
    splash::model::SocketRemote remote(fds[0]);
    // A pass of 2 rows: x 8 bytes, y 4 and inj 2 a row.
    std::vector<uint8_t> x(16, 1), y(8, 2), inj(4, 3);
    const bool ran = remote.pass(splash::model::split::kStep, /*seq=*/1, /*pos=*/0, /*rows=*/2,
                                 /*n_pend=*/0, /*snap=*/-1, /*snap_row=*/0, x.data(), y.data(),
                                 inj.data(), x.size(), y.size(), inj.size());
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
  if (failures == 0) std::printf("split-remote: PASS\n");
  return failures == 0 ? 0 : 1;
}
