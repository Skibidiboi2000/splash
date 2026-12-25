#include "model/NemoStage.hpp"

#include "StderrLine.hpp"
#include "model/NemoChonk.hpp"
#include "model/ShareLink.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace splash::model {
namespace {

// What a command waits for of its head, and the head's connection of the command: the chunks whose rows came, those the
// command is done with, and whether no more will come.
class Chunks final {
public:
  void bring() { change([this] { ++came_; }); }
  void take() { change([this] { ++taken_; }); }
  void end() { change([this] { ended_ = true; }); }
  // Whether chunk `chunk` came.
  bool came(size_t chunk) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return ended_ || came_ > chunk; });
    return came_ > chunk;
  }
  // Until the command took the first `count` chunks, or ended.
  void taken(size_t count) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return ended_ || taken_ >= count; });
  }

private:
  template <class Change> void change(Change &&change) {
    {
      const std::lock_guard lock(mutex_);
      change();
    }
    changed_.notify_all();
  }
  std::mutex mutex_;
  std::condition_variable changed_;
  size_t came_ = 0, taken_ = 0;
  bool ended_ = false;
};

// One head's connection.
class Session final {
public:
  Session(NemoChonk &model, int fd, std::mutex &turn) : model_(model), fd_(fd), turn_(turn) {}

  void serve() {
    split::Header h;
    while (split::readHeader(fd_, &h)) {
      if (h.op == split::kNemoRows) {
        if (!runRows(h)) return;
        continue;
      }
      std::vector<uint8_t> payload(size_t(h.bytes));
      if (!split::readExact(fd_, payload.data(), payload.size())) return;
      std::vector<uint8_t> answer;
      if (failed_.empty()) {
        const std::lock_guard lock(turn_);
        try {
          if (h.op == split::kNemoPlan) plan(h, payload);
          else if (h.op == split::kNemoImage) answer = model_.encodeStageImage(uint32_t(h.rows), uint32_t(h.back), payload);
          else note(h);
        } catch (const std::exception &error) {
          fail(error.what());
        }
      }
      if (h.op == split::kNemoImage && !reply(h, answer)) return;
    }
  }

private:
  void fail(std::string why) {
    logWarning("The split's stage failed: ", why);
    failed_ = std::move(why);
    // The head's GPU waits for no rows of a stage that gave up.
    if (ShareLink *link = model_.shareLink()) link->fail("the stage failed");
  }

  bool reply(split::Header h, std::span<const uint8_t> answer) {
    h.flags = failed_.empty() ? 0 : split::kFail;
    return failed_.empty() ? split::writeMessage(fd_, h, answer.data(), answer.size())
                           : split::writeMessage(fd_, h, failed_.data(), failed_.size());
  }

  void note(const split::Header &h) {
    const uint32_t lane = uint32_t(h.seq), a = uint32_t(h.a), position = uint32_t(h.pos);
    switch (h.op) {
    case split::kNemoReset: return model_.reset(false, lane);
    case split::kNemoCommit: return model_.commitStage(lane, a);
    case split::kNemoCapture: {
      std::vector<uint8_t> &state = states_[a];
      state.resize(model_.snapshotBytes());
      static_cast<void>(model_.captureState(lane, state));
      return;
    }
    case split::kNemoRestore: return model_.restoreState(lane, position, states_.at(a), nullptr, false);
    case split::kNemoDrop: states_.erase(a); return;
    case split::kNemoCopied: return model_.copyPage(a, position);
    case split::kNemoCleared: return model_.clearPage(a);
    default: throw std::invalid_argument("a split's stage does not know the message");
    }
  }

  void plan(const split::Header &h, std::span<const uint8_t> payload) {
    if (ticket_) throw std::invalid_argument("a split's head planned a command before the last one's rows");
    if (h.b <= 0 || payload.size() / sizeof(split::NemoLane) < size_t(h.b))
      throw std::invalid_argument("a split's command has no such lanes");
    std::vector<split::NemoLane> lanes(static_cast<size_t>(h.b));
    std::memcpy(lanes.data(), payload.data(), lanes.size() * sizeof lanes.front());
    payload = payload.subspan(lanes.size() * sizeof lanes.front());
    std::vector<uint32_t> ids(payload.size() / sizeof(uint32_t));
    if (!ids.empty()) std::memcpy(ids.data(), payload.data(), ids.size() * sizeof(uint32_t));
    size_t at = 0;
    for (const split::NemoLane &lane : lanes) {
      if (ids.size() - at < lane.pages) throw std::invalid_argument("a split's command ends early");
      model_.setStagePages(lane.lane, lane.firstPage, std::span(ids).subspan(at, lane.pages));
      at += lane.pages;
    }
    chunks_ = std::make_shared<Chunks>();
    asked_ = {};
    came_ = answered_ = 0;
    left_ = uint32_t(h.rows);
    ticket_ = model_.submitStage(lanes, {.rows = uint32_t(h.rows),
                                         .prompt = h.a != 0,
                                         .reads = h.back != 0,
                                         .stamp = h.stamp,
                                         .tells = (h.flags & split::kShared) != 0,
                                         .bring = [chunks = chunks_](size_t chunk) { chunks->came(chunk); },
                                         .take = [this, chunks = chunks_](size_t chunk) {
                                           if (!chunks->came(chunk)) return;
                                           answer(chunk);
                                           chunks->take();
                                         },
                                         // A failed command takes no more chunks.
                                         .ended = [chunks = chunks_] { chunks->end(); }});
  }

  // Runs on the backend's thread, once the readouts of `chunk` are there.
  void answer(size_t chunk) {
    split::Header h;
    {
      const std::lock_guard lock(asking_);
      h = asked_[chunk % asked_.size()];
    }
    const std::span<const uint8_t> readouts = model_.stageReadouts(uint32_t(h.rows), uint32_t(h.back));
    split::writeMessage(fd_, h, readouts.data(), readouts.size());
    ++answered_;
  }

  // The rows of the next chunk of the command planned last, into the memory it waits for. The command answers.
  bool runRows(const split::Header &h) {
    const std::span<uint8_t> streams = model_.stageStreams(came_, uint32_t(std::max(h.rows, 0)));
    if (!ticket_ || !failed_.empty() || h.rows <= 0 || uint32_t(h.rows) > left_ || h.bytes != streams.size() ||
        h.back < 0 || h.back > h.rows) {
      if (failed_.empty()) fail("a split's head sent rows it did not plan");
      std::vector<uint8_t> dropped(size_t(h.bytes));
      const bool came = split::readExact(fd_, dropped.data(), dropped.size());
      finish();
      return came && reply(unanswered(h), {});
    }
    if (came_ >= model_.stageBuffers()) chunks_->taken(came_ + 1 - model_.stageBuffers());
    if (!split::readExact(fd_, streams.data(), streams.size())) return false;
    {
      const std::lock_guard lock(asking_);
      asked_[came_ % asked_.size()] = h;
      asked_[came_ % asked_.size()].flags = 0;
    }
    ++came_;
    left_ -= uint32_t(h.rows);
    chunks_->bring();
    if (left_) return true;
    finish();
    // Where the command failed, its head hears of it in place of the answer it waits for.
    return answered_ == came_ || reply(unanswered(h), {});
  }

  // The message whose answer the head waits for next: that of the oldest chunk the command did not answer, or `h`.
  split::Header unanswered(const split::Header &h) {
    const std::lock_guard lock(asking_);
    return answered_ < came_ ? asked_[answered_ % asked_.size()] : h;
  }

  // Waits for the command under way, which waits for no more rows.
  void finish() {
    if (!ticket_) return;
    if (left_) chunks_->end();
    try {
      static_cast<void>(ticket_->wait());
    } catch (const std::exception &error) {
      if (failed_.empty()) fail(error.what());
    }
    ticket_.reset();
    if (std::string why = model_.exchangeFailure(); !why.empty() && failed_.empty()) fail(std::move(why));
  }

public:
  // A head that left between a plan and its rows leaves the command waiting.
  ~Session() { finish(); }

private:
  NemoChonk &model_;
  const int fd_;
  std::mutex &turn_;
  std::unordered_map<uint32_t, std::vector<uint8_t>> states_;
  // Why a message failed: this Mac's K/V no longer follows the head's, which hears of it with the next answer.
  std::string failed_;
  // The command under way: the chunks of its rows that came and that were answered, the rows still to come, and the
  // messages of the chunks not answered yet, no more than there are buffers.
  std::shared_ptr<Chunks> chunks_;
  uint32_t came_ = 0, left_ = 0;
  std::atomic<uint32_t> answered_{0};
  std::mutex asking_;
  std::array<split::Header, 4> asked_{};
  std::optional<metal::CommandTicket> ticket_;
};

// How long a head has to open the second connection once it was told where.
constexpr int kShareDoorSeconds = 10;

// Whether a head's passes follow its hello. A query ends with its answer, and
// so does a head this Mac's blocks or files do not fit.
bool answerHello(NemoChonk &model, const std::string &identity, int fd) {
  split::Header h;
  if (!split::readHeader(fd, &h) || h.op != split::kHello || h.bytes > split::kMostHelloBytes) return false;
  std::string body(size_t(h.bytes), '\0');
  if (!split::readExact(fd, body.data(), body.size())) return false;
  const split::Hello hello(std::move(body));
  const std::pair held(model.part().first, model.part().end);
  const auto run = [](std::pair<uint32_t, uint32_t> layers) {
    return "[" + std::to_string(layers.first) + "," + std::to_string(layers.second) + "]";
  };
  std::string refused;
  if (hello.number("proto") != split::kWireProto)
    refused = "another version of Splash (update both Macs)";
  else if (!hello.text("model").empty() && hello.text("model") != identity)
    refused = "its model files are not the head's (serve the same model and variant on both Macs)";
  else if (hello.number("lanes").value_or(1) > model.lanes())
    refused = "it runs fewer requests at once than the head (pass both Macs the same --max-concurrent-requests)";
  else if (hello.number("images").value_or(0) > model.stageImagePatches())
    refused = "it encodes no images, or smaller ones than the head takes (install the model with its vision encoder on "
              "both Macs and pass them the same --max-image-pixels, or --language-only)";
  else if (!hello.query() && hello.layers() != held)
    refused = "it holds layers " + run(held) + ", not " + run(hello.layers().value_or(std::pair(0U, 0U)));
  else if (!hello.query() && (hello.number("share").value_or(0) != 0) != model.part().lends)
    refused = "it holds other experts than its head needs (pass both Macs the same --split-share, off where only one is "
              "an M1 or M2)";
  // The experts' rows take a connection of their own, at a port of this one's address that the answer names.
  const bool lends = refused.empty() && !hello.query() && model.part().lends;
  const std::optional<split::ShareDoor> door = lends ? split::ShareDoor::open(fd) : std::nullopt;
  if (lends && !door) refused = "it cannot listen for the experts' rows";
  const std::string answer =
      refused.empty() ? "{\"layers\":" + run(held) + ",\"pages\":" + std::to_string(model.poolPages()) +
                            (door ? ",\"share_port\":" + std::to_string(door->port()) +
                                        ",\"share_key\":" + std::to_string(door->key())
                                  : std::string()) +
                            "}"
                      : "{\"error\":\"" + refused + "\"}";
  h.flags = refused.empty() ? 0 : split::kFail;
  if (!split::writeMessage(fd, h, answer.data(), answer.size()) || !refused.empty() || hello.query()) return false;
  if (!door) return true;
  const int rows = door->accept(kShareDoorSeconds);
  if (rows >= 0) model.setShareConnection(rows);
  return rows >= 0;
}

} // namespace

void serveNemoStage(NemoChonk &model, const std::string &identity, int fd, std::mutex &turn) {
  hurry();
  // Whoever connects says its hello at once; an idle head says nothing for
  // hours: only the connection's own probes end it.
  split::tune(fd, 10);
  {
    const std::lock_guard lock(turn);
    for (uint32_t lane = 0; lane < model.lanes(); ++lane) model.reset(false, lane);
  }
  // The link lives as long as its head's connection does.
  struct Sharing final {
    NemoChonk &model;
    ~Sharing() { model.setShareConnection(-1); }
  } sharing{model};
  if (!answerHello(model, identity, fd)) return;
  split::tune(fd, 0);
  Session(model, fd, turn).serve();
}

} // namespace splash::model
