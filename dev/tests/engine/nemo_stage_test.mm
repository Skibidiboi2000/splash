// A split's stage of a NemoChonk (serveNemoStage) with its head's own connection
// (NemoStageLink) and a model that copies each chunk's streams to its readouts
// on the GPU: a prompt's chunks come and go through two buffers, however far
// ahead the head sends; a head that leaves in the middle of one, a command that
// fails and a malformed message each end as they should, and the next head is
// served; and a stage says what it cannot do for a head before it serves it.

#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/NemoChonk.hpp"
#include "model/NemoStage.hpp"
#include "model/ShareLink.hpp"
#include "ops/RowCopy.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr uint32_t kChunkRows = 4, kValues = 256, kLanes = 2, kImagePatches = 64;
constexpr size_t kRowBytes = kValues * 2;
// The chunk of the next command whose host step fails.
std::optional<size_t> failingChunk;
} // namespace

namespace splash::model {

// The parts of the model a stage calls, over buffers of a few rows.
struct NemoChonk::Impl final {
  metal::MetalBackend &backend;
  NemoPart part;
  std::array<metal::MetalBuffer, 2> streams;
  metal::MetalBuffer readouts;
  std::string notes;

  Impl(metal::MetalBackend &device, NemoPart held) : backend(device), part(held) {
    for (metal::MetalBuffer *buffer : {&streams[0], &streams[1], &readouts})
      *buffer = backend.allocateBuffer(kChunkRows * kRowBytes, metal::BufferStorage::Shared, "test rows");
  }
};

NemoChonk::NemoChonk(metal::MetalBackend &backend, const std::filesystem::path &, uint32_t, uint32_t, uint32_t, uint32_t,
                     bool, NemoExpertStreaming, std::optional<std::filesystem::path>, uint32_t, NemoPart part,
                     std::shared_ptr<NemoStageLink>)
    : impl_(std::make_unique<Impl>(backend, part)) {}
NemoChonk::~NemoChonk() = default;
uint32_t NemoChonk::lanes() const noexcept { return kLanes; }
uint32_t NemoChonk::poolPages() const noexcept { return 640; }
const NemoPart &NemoChonk::part() const noexcept { return impl_->part; }
uint32_t NemoChonk::stageBuffers() const noexcept { return 2; }
uint32_t NemoChonk::stageImagePatches() const noexcept { return kImagePatches; }
std::span<uint8_t> NemoChonk::stageStreams(uint32_t chunk, uint32_t rows) {
  if (rows > kChunkRows) return {};
  return {static_cast<uint8_t *>(impl_->streams[chunk % 2].contents()), rows * kRowBytes};
}
std::span<const uint8_t> NemoChonk::stageReadouts(uint32_t rows, uint32_t back) const {
  return {static_cast<const uint8_t *>(impl_->readouts.contents()) + (rows - back) * kRowBytes, back * kRowBytes};
}
metal::CommandTicket NemoChonk::submitStage(std::span<const split::NemoLane> lanes, const NemoStageRun &run) {
  impl_->notes += run.prompt ? "P" : "S";
  if (lanes.front().position == 666) throw std::invalid_argument("a lane does not follow its head's");
  metal::CommandGraph graph;
  uint32_t left = run.rows;
  for (size_t c = 0; left; ++c) {
    const uint32_t rows = std::min(left, kChunkRows);
    left -= rows;
    graph.host([bring = run.bring, c] { bring(c); });
    ops::RowCopy::add(graph, impl_->streams[c % 2], {0, kValues, 0}, impl_->readouts, {0, kValues, 0}, rows, kValues);
    graph.host([take = run.take, c] {
      if (failingChunk == c) throw std::runtime_error("the test's chunk failed");
      take(c);
    });
  }
  return impl_->backend.submitCommandAsync(graph.command(), run.ended);
}
void NemoChonk::setStagePages(uint32_t, uint32_t, std::span<const uint32_t>) {}
void NemoChonk::reset(bool, uint32_t lane) { impl_->notes += "r" + std::to_string(lane); }
void NemoChonk::commitStage(uint32_t lane, uint32_t rows) {
  impl_->notes += "c" + std::to_string(lane) + std::to_string(rows);
}
uint64_t NemoChonk::snapshotBytes() const noexcept { return 8; }
std::shared_ptr<const NemoStageLink::State> NemoChonk::captureState(uint32_t, std::span<uint8_t>) const { return {}; }
void NemoChonk::restoreState(uint32_t, uint32_t, std::span<const uint8_t>, const NemoStageLink::State *, bool) {}
void NemoChonk::copyPage(uint32_t, uint32_t) {}
void NemoChonk::clearPage(uint32_t) {}
void NemoChonk::setShareConnection(int) {}
ShareLink *NemoChonk::shareLink() const noexcept { return nullptr; }
std::string NemoChonk::exchangeFailure() const { return {}; }
std::vector<uint8_t> NemoChonk::encodeStageImage(uint32_t, uint32_t, std::span<const uint8_t> pixels) {
  return {pixels.begin(), pixels.end()};
}

} // namespace splash::model

namespace {

using namespace splash;
using model::NemoStageLink;
using model::SocketRemote;
using splash::test::require;

// The stage's Mac: serves one head after another on a port of this one.
class Stage final {
public:
  Stage(metal::MetalBackend &backend, bool lends = false)
      : model_(backend, {}, 0, kChunkRows, 0, kLanes, false, {}, std::nullopt, 1, {20, 40, lends}) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof address;
    listener_ = ::socket(AF_INET, SOCK_STREAM, 0);
    require(listener_ >= 0 && ::bind(listener_, reinterpret_cast<sockaddr *>(&address), sizeof address) == 0 &&
                ::listen(listener_, 1) == 0 && ::getsockname(listener_, reinterpret_cast<sockaddr *>(&address), &length) == 0,
            "no listener");
    port_ = std::to_string(ntohs(address.sin_port));
    thread_ = std::thread([this] {
      for (int fd; (fd = ::accept(listener_, nullptr, nullptr)) >= 0; ::close(fd), ++served_)
        model::serveNemoStage(model_, "files", fd, turn_);
    });
  }
  ~Stage() {
    stop();
    thread_.join();
  }
  void stop() const { ::shutdown(listener_, SHUT_RDWR), ::close(listener_); }

  std::shared_ptr<NemoStageLink> head() const {
    auto socket = std::make_unique<SocketRemote>();
    const std::string why = socket->open("127.0.0.1", port_, needs());
    require(why.empty(), ("the stage refused its head: " + why).c_str());
    return std::make_shared<NemoStageLink>(std::move(socket));
  }
  static SocketRemote::Needs needs() {
    return {.model = "files", .layers = {20, 40}, .lanes = kLanes, .imagePatches = kImagePatches};
  }
  std::string refusal(const SocketRemote::Needs &needs) const {
    SocketRemote socket;
    const std::string why = socket.open("127.0.0.1", port_, needs);
    require(socket.refused(), "a head the stage does not fit was served");
    return why;
  }
  const std::string &port() const noexcept { return port_; }

private:
  model::NemoChonk model_;
  std::mutex turn_;
  std::atomic<int> served_{0};
  int listener_ = -1;
  std::string port_;
  std::thread thread_;
};

std::vector<uint8_t> rowsOf(uint32_t rows, uint32_t seed) {
  std::vector<uint8_t> bytes(rows * kRowBytes);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * 7 + seed * 31 + i / 256);
  return bytes;
}

const std::vector<uint32_t> kPages{0, 1, 2};

void plan(NemoStageLink &head, std::span<const uint32_t> chunks, uint32_t position = 0) {
  std::vector<NemoStageLink::Lane> lanes;
  for (const uint32_t rows : chunks) {
    lanes.push_back({0, position, rows, false, kPages});
    position += rows;
  }
  head.plan(lanes, true);
}

bool answered(NemoStageLink &head, uint32_t rows, uint32_t back, uint32_t seed) {
  std::vector<uint8_t> readouts(rows * kRowBytes);
  const std::vector<uint8_t> expected = rowsOf(rows, seed);
  return head.await(rows, back, readouts.data(), kRowBytes) &&
         std::memcmp(readouts.data() + (rows - back) * kRowBytes, expected.data() + (rows - back) * kRowBytes, back * kRowBytes) == 0;
}

// The chunks go out on a thread of their own while the head awaits the first, as a head's GPU runs on meanwhile.
void prompt(NemoStageLink &head, uint32_t seed) {
  const std::array<uint32_t, 4> chunks{4, 4, 4, 2};
  plan(head, chunks, seed);
  std::thread sender([&] {
    for (uint32_t c = 0; c < chunks.size(); ++c) static_cast<void>(head.send(chunks[c], chunks[c], rowsOf(chunks[c], seed + c)));
  });
  bool right = true;
  for (uint32_t c = 0; c < chunks.size(); ++c) right = answered(head, chunks[c], chunks[c], seed + c) && right;
  sender.join();
  require(right, "a prompt's chunks came back wrong");
}

void testPromptsAndSteps(const Stage &stage) {
  const auto head = stage.head();
  for (uint32_t round = 0; round < 20; ++round) {
    prompt(*head, 14 * round);
    // A step, whose head reads some of the rows.
    const std::array lanes{NemoStageLink::Lane{1, round * 3, 3, true, kPages}};
    head->plan(lanes, false);
    require(head->send(3, 2, rowsOf(3, 90 + round)) && answered(*head, 3, 2, 90 + round), "a step came back wrong");
    head->commit(1, 2);
  }
  const std::vector<uint8_t> pixels = rowsOf(1, 5);
  std::vector<uint8_t> embeddings(pixels.size());
  require(head->encode(2, 2, pixels, embeddings) && embeddings == pixels, "an image came back wrong");
}

void testAHeadLeavesMidPrompt(const Stage &stage) {
  for (uint32_t sent = 0; sent < 3; ++sent) {
    auto head = stage.head();
    const std::array<uint32_t, 3> chunks{4, 4, 4};
    plan(*head, chunks);
    for (uint32_t c = 0; c < sent; ++c) static_cast<void>(head->send(4, 4, rowsOf(4, c)));
    head.reset();
    prompt(*stage.head(), sent);
  }
}

// A failed command ends its backend, and in the server the stage's engine with it: the head hears why first.
void testACommandFails(const char *metallib) {
  for (const size_t failing : {size_t{0}, size_t{1}, size_t{2}}) {
    metal::MetalBackend backend(metallib);
    const Stage stage(backend);
    const auto head = stage.head();
    failingChunk = failing;
    const std::array<uint32_t, 3> chunks{4, 4, 4};
    plan(*head, chunks);
    for (uint32_t c = 0; c < chunks.size(); ++c) static_cast<void>(head->send(4, 4, rowsOf(4, c)));
    for (uint32_t c = 0; c < failing; ++c) require(answered(*head, 4, 4, c), "a chunk before the failed one was lost");
    require(!answered(*head, 4, 4, uint32_t(failing)) && head->isLost(), "a failed command answered");
    require(head->lost().find("the test's chunk failed") != std::string::npos,
            ("the head did not hear why: " + head->lost()).c_str());
    failingChunk.reset();
  }
}

void testWrongMessages(const Stage &stage) {
  {
    const auto head = stage.head();
    const std::array<uint32_t, 1> chunk{4};
    plan(*head, chunk, 666);
    static_cast<void>(head->send(4, 4, rowsOf(4, 0)));
    require(!answered(*head, 4, 4, 0) && head->lost().find("does not follow its head's") != std::string::npos,
            "a refused plan answered");
  }
  {
    // More lanes than the message holds.
    SocketRemote socket;
    require(socket.open("127.0.0.1", stage.port(), Stage::needs()).empty(), "no connection");
    model::split::Header h;
    h.op = model::split::kNemoPlan;
    h.rows = 4;
    h.b = 0x7fffffff;
    const model::split::NemoLane lane{0, 0, 4, 0, 0, 0};
    const iovec parts[]{model::split::part(&lane, sizeof lane)};
    uint32_t id = 0;
    require(socket.tell(h, parts, nullptr), "the plan did not go out");
    h.op = model::split::kNemoRows;
    h.b = 0;
    h.back = 4;
    const std::vector<uint8_t> rows = rowsOf(4, 0);
    const iovec streams[]{model::split::part(rows.data(), rows.size())};
    std::vector<uint8_t> readouts(rows.size());
    require(socket.tell(h, streams, &id) && !socket.hear(id, readouts.data(), readouts.size()) &&
                socket.lost().find("no such lanes") != std::string::npos,
            "a plan of more lanes than it holds was run");
  }
  prompt(*stage.head(), 3);
}

void testRefusals(const Stage &stage) {
  auto needs = Stage::needs();
  needs.model = "others";
  require(stage.refusal(needs).find("model files") != std::string::npos, "other files were taken");
  needs = Stage::needs(), needs.lanes = kLanes + 1;
  require(stage.refusal(needs).find("fewer requests") != std::string::npos, "more lanes than the stage's were taken");
  needs = Stage::needs(), needs.layers = {16, 40};
  require(stage.refusal(needs).find("it holds layers [20,40]") != std::string::npos, "other layers were taken");
  needs = Stage::needs(), needs.share = 1;
  require(stage.refusal(needs).find("--split-share") != std::string::npos, "experts nobody lends were taken");
  needs = Stage::needs(), needs.imagePatches = kImagePatches + 1;
  require(stage.refusal(needs).find("smaller ones than the head") != std::string::npos,
          "images the stage does not encode were taken");
  prompt(*stage.head(), 9);
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  // A wait that never ends fails the test.
  ::alarm(120);
  try {
    metal::MetalBackend backend(argv[1]);
    {
      const Stage stage(backend);
      testPromptsAndSteps(stage);
      testAHeadLeavesMidPrompt(stage);
      testWrongMessages(stage);
      testRefusals(stage);
    }
    testACommandFails(argv[1]);
    std::cout << "nemo stage tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    // The stage's thread may still wait.
    ::_exit(1);
  }
}
