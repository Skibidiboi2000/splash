#include "model/NemoSplit.hpp"

#include <algorithm>

namespace splash::model {

void NemoStageLink::note(split::NemoOp op, uint32_t lane, uint32_t position, uint32_t a) {
  split::Header h;
  h.op = op;
  h.seq = int(lane);
  h.pos = int(position);
  h.a = int(a);
  socket_->leave(h, {});
}

std::shared_ptr<const NemoStageLink::State> NemoStageLink::capture(uint32_t lane) {
  const uint32_t id = states_++;
  note(split::kNemoCapture, lane, 0, id);
  return std::make_shared<const State>(shared_from_this(), id);
}

void NemoStageLink::plan(std::span<const Lane> lanes, bool prompt, bool reads, uint32_t stamp, bool tells) {
  std::vector<split::NemoLane> planned;
  std::vector<uint32_t> changed;
  uint32_t rows = 0;
  for (const Lane &lane : lanes) {
    if (pages_.size() <= lane.lane) pages_.resize(size_t{lane.lane} + 1);
    std::vector<uint32_t> &sent = pages_[lane.lane];
    const auto first = size_t(std::ranges::mismatch(lane.pages, sent).in1 - lane.pages.begin());
    planned.push_back({lane.lane, lane.position, lane.rows, lane.keeps, uint32_t(first),
                       uint32_t(lane.pages.size() - first)});
    changed.insert(changed.end(), lane.pages.begin() + ptrdiff_t(first), lane.pages.end());
    // The ids past these stay on the stage, for the lane's longer list later.
    if (sent.size() < lane.pages.size()) sent.resize(lane.pages.size());
    std::ranges::copy(lane.pages.subspan(first), sent.begin() + ptrdiff_t(first));
    rows += lane.rows;
  }
  split::Header h;
  h.op = split::kNemoPlan;
  h.flags = tells ? split::kShared : 0;
  h.stamp = stamp;
  h.rows = int(rows);
  h.back = reads;
  h.a = prompt;
  h.b = int(planned.size());
  const iovec parts[]{split::part(planned.data(), planned.size() * sizeof planned.front()),
                      split::part(changed.data(), changed.size() * sizeof(uint32_t))};
  // A stage lost here is found by the rows that follow.
  static_cast<void>(socket_->tell(h, parts, nullptr));
}

bool NemoStageLink::send(uint32_t rows, uint32_t back, std::span<const uint8_t> streams) {
  split::Header h;
  h.op = split::kNemoRows;
  h.rows = int(rows);
  h.back = int(back);
  const iovec parts[]{split::part(streams.data(), streams.size())};
  uint32_t id = 0;
  const bool told = socket_->tell(h, parts, &id);
  {
    const std::lock_guard lock(sending_);
    sent_.push_back(told ? std::optional(id) : std::nullopt);
  }
  wasSent_.notify_all();
  return told;
}

bool NemoStageLink::await(uint32_t rows, uint32_t back, uint8_t *readouts, size_t rowBytes) {
  std::optional<uint32_t> id;
  {
    std::unique_lock lock(sending_);
    wasSent_.wait(lock, [&] { return !sent_.empty(); });
    id = sent_.front();
    sent_.pop_front();
  }
  return id && socket_->hear(*id, readouts + size_t(rows - back) * rowBytes, back * rowBytes);
}

bool NemoStageLink::encode(uint32_t height, uint32_t width, std::span<const uint8_t> pixels,
                           std::span<uint8_t> embeddings) {
  split::Header h;
  h.op = split::kNemoImage;
  h.rows = int(height);
  h.back = int(width);
  const iovec parts[]{split::part(pixels.data(), pixels.size())};
  uint32_t id = 0;
  return socket_->tell(h, parts, &id) && socket_->hear(id, embeddings.data(), embeddings.size());
}

} // namespace splash::model
