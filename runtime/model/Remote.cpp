#include "model/Remote.hpp"

#include "AwakeClock.hpp"

#include <netdb.h>

#include <chrono>
#include <cstring>
#include <thread>
#include <utility>

namespace splash::model {
namespace {

// How long a stage may take to answer a pass before the link is lost, less
// than the head's own command watchdog (supervision) waits: a full chunk takes
// seconds. Its hello waits for its engine to calibrate its Neural Engine. And
// how long a head looks for a stage whose engine does not listen yet.
constexpr int kAnswerSeconds = 100;
constexpr int kHelloSeconds = 900;
constexpr int kOpenSeconds = 60;
// How long the stage may take to let the second connection in: longer than it
// waits for it (kShareDoorSeconds).
constexpr int kDoorSeconds = 15;

constexpr const char *kEnded = "the stage stopped answering (the connection ended)";
constexpr const char *kFailed = "the stage stopped answering (the connection failed)";

} // namespace

size_t RemotePass::Captures::bytes() const noexcept {
  size_t count = 0;
  for (const split::CaptureSpan &span : spans) count += span.rows;
  return layers.size() * count * row;
}

SocketRemote::~SocketRemote() {
  const std::lock_guard lock(mutex_);
  if (fd_ >= 0) {
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
  }
  if (shareFd_ >= 0) ::close(shareFd_);
}

namespace {

// A connection to host:port, or -1 with why there is none.
int dial(const std::string &host, const std::string &port, std::string *why) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo *found = nullptr;
  if (const int error = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &found); error != 0) {
    *why = "cannot resolve " + host + ": " + ::gai_strerror(error);
    return -1;
  }
  *why = "no address for " + host;
  int connected = -1;
  for (const addrinfo *at = found; at && connected < 0; at = at->ai_next) {
    const int fd = ::socket(at->ai_family, at->ai_socktype, at->ai_protocol);
    if (fd < 0) continue;
    if (::connect(fd, at->ai_addr, at->ai_addrlen) == 0) {
      connected = fd;
    } else {
      *why = "cannot reach " + host + ":" + port + " (" + std::strerror(errno) + ")";
      ::close(fd);
    }
  }
  ::freeaddrinfo(found);
  return connected;
}

// Where a stage takes the connection of the FFNs' exchanges, and the word that
// opens it; port 0 where it does not share.
struct Door final {
  uint32_t port = 0, key = 0;
};

// The stage's answer to a hello of `body`: why not, or "" once it serves the
// head, with the `pages` it holds and its `door`; `refused` where it said so.
std::string greet(int fd, const std::string &body, bool *refused, uint32_t *pages, Door *door) {
  split::tune(fd, kHelloSeconds);
  split::Header hello, answer;
  hello.op = split::kHello;
  if (!split::writeMessage(fd, hello, body.data(), body.size()) || !split::readHeader(fd, &answer) ||
      answer.op != split::kHello || answer.bytes > split::kMostHelloBytes)
    return kEnded;
  std::string text(size_t(answer.bytes), '\0');
  if (!split::readExact(fd, text.data(), text.size())) return kEnded;
  const split::Hello told(std::move(text));
  *pages = told.number("pages").value_or(0);
  *door = {told.number("share_port").value_or(0), told.number("share_key").value_or(0)};
  *refused = (answer.flags & split::kFail) || !*pages;
  if (!*refused) return {};
  const std::string_view why = told.text("error");
  return "the stage refused the split: " + (why.empty() ? "it names no KV pages" : std::string(why));
}

} // namespace

std::string SocketRemote::open(const std::string &host, const std::string &port, const Needs &needs) {
  const std::string body = "{\"proto\":" + std::to_string(split::kWireProto) + ",\"model\":\"" +
                           std::string(needs.model) + "\",\"yarn\":" + std::to_string(needs.yarn) +
                           ",\"units\":" + std::to_string(needs.units) +
                           ",\"share\":" + std::to_string(needs.share) +
                           (needs.lanes ? ",\"lanes\":" + std::to_string(needs.lanes) : std::string()) +
                           (needs.imagePatches ? ",\"images\":" + std::to_string(needs.imagePatches) : std::string()) +
                           ",\"layers\":[" + std::to_string(needs.layers.first) + "," +
                           std::to_string(needs.layers.second) + "]}";
  const auto deadline = AwakeClock::now() + std::chrono::seconds(kOpenSeconds);
  for (;;) {
    std::string why;
    if (const int fd = dial(host, port, &why); fd >= 0) {
      Door door;
      why = greet(fd, body, &refused_, &pages_, &door);
      if (why.empty()) {
        split::tune(fd, kAnswerSeconds);
        // Without it each Mac runs its own layers whole.
        std::string shut;
        if (door.port && (shareFd_ = dial(host, std::to_string(door.port), &shut)) >= 0) {
          split::tune(shareFd_, kDoorSeconds);
          iovec word[]{split::part(&door.key, sizeof door.key)};
          uint32_t answer = ~door.key;
          if (!split::writeParts(shareFd_, word) || !split::readExact(shareFd_, &answer, sizeof answer) ||
              answer != door.key)
            ::close(std::exchange(shareFd_, -1));
        }
        const std::lock_guard lock(mutex_);
        fd_ = fd;
        return {};
      }
      ::close(fd);
    }
    if (refused_ || AwakeClock::now() >= deadline) return why;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

std::string SocketRemote::lost() const {
  const std::lock_guard lock(mutex_);
  return lost_;
}

bool SocketRemote::ended() const {
  const std::lock_guard lock(mutex_);
  return ended_;
}

void SocketRemote::abandon(std::string why) {
  // A pass that waits for its answer holds the lock: it ends with the connection.
  if (!isLost() && fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
  const std::lock_guard lock(mutex_);
  static_cast<void>(lose(std::move(why), true));
}

bool SocketRemote::lose(std::string why, bool ended) {
  if (lost_.empty()) {
    ended_ = ended || why == kEnded || why == kFailed;
    lost_ = std::move(why);
  }
  isLost_.store(true, std::memory_order_release);
  return false;
}

bool SocketRemote::answered(uint32_t id, const char *failure, uint64_t *bytes) {
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) return lose(kEnded);
  if (answer.id != id) return lose("the stage answered a message that was not sent");
  if (answer.flags & split::kFail) {
    std::string text(size_t(answer.bytes), '\0');
    if (!split::readExact(fd_, text.data(), text.size())) return lose(kEnded);
    return lose(failure + text);
  }
  *bytes = answer.bytes;
  return true;
}

bool SocketRemote::send(const RemotePass &pass, uint16_t flags, uint32_t *id) {
  split::Header h;
  h.op = pass.kind;
  h.flags = pass.shared ? flags | split::kShared : flags;
  h.stamp = pass.shared.value_or(0);
  h.id = *id = nextId_++;
  h.seq = pass.seq;
  h.pos = pass.pos;
  h.rows = pass.rows;
  h.back = pass.back;
  h.a = pass.laneCap;
  h.b = pass.lanes;
  const bool captures = !pass.captures.empty();
  const std::span<const uint32_t> layers = captures ? std::span(pass.captures.layers) : std::span<const uint32_t>{};
  const std::span<const split::CaptureSpan> spans =
      captures ? std::span(pass.captures.spans) : std::span<const split::CaptureSpan>{};
  h.pad[0] = uint32_t(layers.size());
  h.pad[1] = uint32_t(spans.size());
  const size_t stream = size_t(pass.rows) * pass.rowBytes;
  h.bytes = stream + pass.layout.size() + layers.size_bytes() + spans.size_bytes();
  if (!sendLeft()) return false;
  iovec parts[]{split::part(&h, sizeof h), split::part(pass.stream, stream),
                split::part(pass.layout.data(), pass.layout.size()), split::part(layers.data(), layers.size_bytes()),
                split::part(spans.data(), spans.size_bytes())};
  return split::writeParts(fd_, parts) || lose(kFailed);
}

bool SocketRemote::pass(const RemotePass &pass) {
  const std::lock_guard lock(mutex_);
  if (!settle()) return false;
  if (pass.kind != split::kPrefill && !kept_.empty()) return lose("the stage still keeps a prompt's captures");
  uint32_t id = 0;
  uint64_t bytes = 0;
  if (!send(pass, 0, &id) || !answered(id, "the stage refused the pass: ", &bytes)) return false;
  // The stream of the rows read back, then the captures of the quiet chunks
  // before this one and its own, layer by layer in the order they went out.
  const size_t stream = size_t(pass.back) * pass.rowBytes;
  size_t expected = stream + pass.captures.bytes();
  for (const RemotePass::Captures &quiet : kept_) expected += quiet.bytes();
  if (bytes != expected) return lose("the stage sent the wrong number of bytes back");
  if (!split::readExact(fd_, static_cast<uint8_t *>(pass.stream) + size_t(pass.rows - pass.back) * pass.rowBytes,
                        stream))
    return lose(kEnded);
  for (const RemotePass::Captures &quiet : std::exchange(kept_, {}))
    if (!readCaptures(quiet)) return false;
  return readCaptures(pass.captures);
}

bool SocketRemote::readCaptures(const RemotePass::Captures &captures) {
  for (const uint32_t slot : captures.slots)
    for (const split::CaptureSpan &span : captures.spans)
      for (uint32_t row = 0; row < span.rows; ++row)
        if (!split::readExact(fd_, captures.rows + uint64_t(span.dest + row) * captures.rowWidth +
                                       uint64_t(slot) * captures.row,
                              captures.row))
          return lose(kEnded);
  return true;
}

bool SocketRemote::post(const RemotePass &pass) {
  const std::lock_guard lock(mutex_);
  if (isLost() || fd_ < 0) return false;
  // The head runs at most one chunk ahead of the stage: wait for the oldest
  // answer before sending a third chunk.
  while (owed_.size() >= 2)
    if (!readOwed()) return false;
  uint32_t id = 0;
  if (!send(pass, split::kQuiet, &id)) return false;
  owed_.push_back(id);
  if (!pass.captures.empty()) kept_.push_back(pass.captures);
  return true;
}

bool SocketRemote::readOwed() {
  const uint32_t id = owed_.front();
  owed_.pop_front();
  uint64_t bytes = 0;
  if (!answered(id, "the stage refused the pass: ", &bytes)) return false;
  return !bytes || lose("the stage sent the wrong number of bytes back");
}

bool SocketRemote::settle() {
  if (isLost() || fd_ < 0) return false;
  while (!owed_.empty())
    if (!readOwed()) return false;
  return true;
}

bool SocketRemote::control(split::Op op, int seq, uint32_t pos, uint32_t a) {
  const std::lock_guard lock(mutex_);
  if (!settle() || !sendLeft()) return false;
  split::Header h;
  h.op = op;
  h.id = nextId_++;
  h.seq = seq;
  h.pos = int(pos);
  h.a = int(a);
  if (!split::writeMessage(fd_, h, nullptr, 0)) return lose(kFailed);
  split::Header answer;
  if (!split::readHeader(fd_, &answer)) return lose(kEnded);
  if (answer.id != h.id) return lose("the stage answered a message that was not sent");
  // The stage answers in order: a payload left unread would be the next header.
  std::vector<uint8_t> drop(size_t(answer.bytes));
  if (!split::readExact(fd_, drop.data(), drop.size())) return lose(kEnded);
  return !(answer.flags & split::kFail);
}

void SocketRemote::leave(split::Op op, uint32_t pos, uint32_t a, std::span<const std::byte> payload) {
  split::Header h;
  h.op = op;
  h.pos = int(pos);
  h.a = int(a);
  leave(h, payload);
}

void SocketRemote::leave(split::Header h, std::span<const std::byte> payload) {
  h.bytes = payload.size();
  const std::lock_guard lock(leftMutex_);
  const auto *header = reinterpret_cast<const uint8_t *>(&h);
  const auto *bytes = reinterpret_cast<const uint8_t *>(payload.data());
  left_.insert(left_.end(), header, header + sizeof h);
  left_.insert(left_.end(), bytes, bytes + payload.size());
  forgetTables_ = forgetTables_ || h.op == split::kReleased;
}

bool SocketRemote::tell(split::Header h, std::span<const iovec> parts, uint32_t *id) {
  const std::lock_guard lock(mutex_);
  if (!sendLeft()) return false;
  h.id = nextId_++;
  if (id) *id = h.id;
  std::vector<iovec> all{split::part(&h, sizeof h)};
  for (const iovec &part : parts) {
    h.bytes += part.iov_len;
    all.push_back(part);
  }
  return split::writeParts(fd_, all) || lose(kFailed);
}

bool SocketRemote::hear(uint32_t id, void *data, size_t bytes) {
  const std::lock_guard lock(mutex_);
  uint64_t sent = 0;
  if (isLost() || fd_ < 0 || !answered(id, "the stage refused the pass: ", &sent)) return false;
  if (sent != bytes) return lose("the stage sent the wrong number of bytes back");
  return split::readExact(fd_, data, bytes) || lose(kEnded);
}

bool SocketRemote::sendLeft() {
  if (isLost() || fd_ < 0) return false;
  std::vector<uint8_t> notes;
  {
    const std::lock_guard lock(leftMutex_);
    notes.swap(left_);
    if (std::exchange(forgetTables_, false)) tables_.clear();
  }
  iovec parts[]{split::part(notes.data(), notes.size())};
  return split::writeParts(fd_, parts) || lose(kFailed);
}

bool SocketRemote::note(split::Op op, int seq, uint32_t pos, uint32_t a, uint32_t b,
                        std::span<const std::byte> payload) {
  if (!sendLeft()) return false;
  split::Header h;
  h.op = op;
  h.seq = seq;
  h.pos = int(pos);
  h.a = int(a);
  h.b = int(b);
  return split::writeMessage(fd_, h, payload.data(), payload.size()) || lose(kFailed);
}

void SocketRemote::copied(std::span<const kv::PageCopy> copies) {
  static_assert(sizeof(kv::PageCopy) == 2 * sizeof(uint32_t), "a page copy is two ids on the wire");
  leave(split::kCopied, 0, 0, std::as_bytes(copies));
}

void SocketRemote::released(uint32_t first, uint32_t pages) { leave(split::kReleased, first, pages, {}); }

void SocketRemote::table(int seq, uint32_t unit, std::span<const uint32_t> pages, bool checked) {
  const std::lock_guard lock(mutex_);
  // First what the engine left: a page released since may be in the list again.
  if (seq < 0 || !sendLeft()) return;
  if (tables_.size() <= size_t(seq)) tables_.resize(size_t(seq) + 1);
  std::vector<Table> &lists = tables_[size_t(seq)];
  if (lists.size() <= unit) lists.resize(size_t{unit} + 1);
  Table &sent = lists[unit];
  const auto same = size_t(std::ranges::mismatch(pages, sent.pages).in1 - pages.begin());
  if (same == pages.size() && same == sent.pages.size() && checked == sent.checked) return;
  if (!note(split::kPages, seq, uint32_t(same), checked, unit, std::as_bytes(pages.subspan(same)))) return;
  // Not `sent`, which sending the notes left may have dropped with every list.
  if (tables_.size() > size_t(seq) && tables_[size_t(seq)].size() > unit)
    tables_[size_t(seq)][unit] = {{pages.begin(), pages.end()}, checked};
}

void SocketRemote::images(int seq, std::span<const split::ImageRows> images) {
  const std::lock_guard lock(mutex_);
  if (seq < 0 || isLost()) return;
  if (images_.size() <= size_t(seq)) images_.resize(size_t(seq) + 1);
  if (std::ranges::equal(images_[size_t(seq)], images)) return;
  if (note(split::kImages, seq, 0, 0, 0, std::as_bytes(images))) images_[size_t(seq)].assign(images.begin(), images.end());
}

void SocketRemote::save(int seq, uint32_t state, uint32_t tokens) {
  const std::lock_guard lock(mutex_);
  static_cast<void>(note(split::kSave, seq, tokens, state, 0, {}));
}

void SocketRemote::commit(std::span<const uint32_t> retainedRows) {
  const std::lock_guard lock(mutex_);
  static_cast<void>(note(split::kCommit, -1, 0, 0, 0, std::as_bytes(retainedRows)));
}

} // namespace splash::model
