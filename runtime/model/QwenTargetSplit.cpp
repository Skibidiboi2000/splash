#include "model/QwenTarget.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

// A model split across Macs by layers: what a head and a stage of any family
// that splits (QwenTarget::splitRowBytes) share.
namespace splash::model {

// The stream of the rows the head reads, and then the draft's captures: each
// slot's rows of every span, in the head's order.
void QwenTarget::leaveStageRows(const PrefillStep &step, const metal::MetalBuffer &stream) const {
  // Rows the chunk was not told to capture would go back as whatever the arena
  // held, and the head's draft would only accept less.
  if (!step.decode && !stagePass_.slots.empty() && step.sequences.front().captureCount != stagePass_.spans.size())
    throw std::logic_error("a split's stage captures other rows than its head asked for");
  // The captured rows are a row of every capture's hidden values: slot s of
  // row r at r * capturedHiddenSize + s * hiddenSize, a slot for every layer
  // the draft reads, those before this run too.
  takeStageRows_ = [stream, captured = step.decode ? step.decode->capturedTargetHidden : step.buffers.captured,
                    first = step.rows - stagePass_.back, pass = stagePass_, bytes = splitRowBytes(),
                    width = geometry_.hiddenSize * sizeof(uint16_t),
                    rowWidth = geometry_.capturedHiddenSize() * sizeof(uint16_t)] {
    if (pass.back)
      std::memcpy(pass.out, static_cast<const uint8_t *>(stream.contents()) + first * bytes, pass.back * bytes);
    const auto *source = static_cast<const uint8_t *>(captured.contents());
    auto *destination = static_cast<uint8_t *>(pass.captures);
    for (const uint32_t slot : pass.slots)
      for (const split::CaptureSpan &span : pass.spans)
        for (uint32_t row = 0; row < span.rows; ++row, destination += width)
          std::memcpy(destination, source + (span.dest + row) * rowWidth + slot * width, width);
  };
}

// The host step runs once the command's work before it is done and holds the
// work after it: never inside a GPU wait, which a slow network could time out.
bool QwenTarget::addHop(PrefillStep &step, const metal::MetalBuffer &stream) const {
  const QwenTargetDecodeBuffers *decode = step.decode;
  auto pass = std::make_shared<RemotePass>();
  pass->kind = decode ? split::kStep : split::kPrefill;
  pass->rows = int(step.rows);
  pass->stream = stream.contents();
  pass->rowBytes = splitRowBytes();
  // The draft's captures of the stage's layers, which go into the head's own
  // rows of their slots: a decode step's every row, a prompt chunk's its
  // sequences' (each its chunk row and the captured row it lands in).
  RemotePass::Captures &captures = pass->captures;
  const std::span<const uint32_t> read = geometry_.captureLayers();
  for (uint32_t slot = 0; slot < read.size(); ++slot)
    if (const uint32_t layer = captureLayer(read[slot]); layer >= heldHi() && layer < geometry_.layers) {
      captures.layers.push_back(read[slot]);
      captures.slots.push_back(slot);
    }
  const bool stageCaptures = !captures.layers.empty();
  if (stageCaptures && decode) captures.spans.push_back({0, 0, step.rows});
  if (stageCaptures && !decode)
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      for (const QwenTargetPrefillCapture &capture : std::span(sequence.captures).first(sequence.captureCount))
        if (capture.rows) captures.spans.push_back({capture.sourceStart, capture.destinationStart, capture.rows});
  const metal::MetalBuffer captured = decode ? decode->capturedTargetHidden : step.buffers.captured;
  captures.rows = static_cast<uint8_t *>(captured.contents());
  captures.row = geometry_.hiddenSize * sizeof(uint16_t);
  captures.rowWidth = geometry_.capturedHiddenSize() * sizeof(uint16_t);

  // Each sequence's page lists as the pass reads them, its base pages' and its
  // window pages', its images, and the states it reaches.
  struct Sequence final {
    int seq;
    bool checked;
    std::vector<std::vector<uint32_t>> lists;
    std::vector<split::ImageRows> images;
    std::vector<QwenTargetStageSave> saves;
  };
  std::vector<Sequence> held;
  for (const QwenTargetPrefillSequence &sequence : step.sequences) {
    std::vector<std::vector<uint32_t>> lists{{sequence.stagePages.begin(), sequence.stagePages.end()}};
    lists.insert(lists.end(), sequence.stageWindows.begin(), sequence.stageWindows.end());
    held.push_back({int(sequence.stage), sequence.stageChecked, std::move(lists),
                    {sequence.stageImages.begin(), sequence.stageImages.end()}, sequence.stageSaves});
  }
  std::vector<split::StageLane> lanes;
  if (decode) {
    pass->laneCap = int(decode->step.laneCap);
    pass->lanes = int(decode->step.lanes);
    pass->back = pass->rows;
    for (uint32_t lane = 0; lane < decode->step.lanes; ++lane)
      lanes.push_back({step.sequences[lane].stage, uint32_t(step.chunks[lane].committed_tokens), 0, 0});
  } else {
    // A prompt chunk is one request's, whose last row alone the head reads.
    pass->seq = int(step.sequences.front().stage);
    pass->pos = int(step.chunks.front().committed_tokens);
    pass->back = std::ranges::any_of(step.sequences, &QwenTargetPrefillSequence::readsFinal) ? 1 : 0;
  }
  // A chunk whose answer the head reads nothing of, now or in this command: the
  // captures of a command's chunks come with its last one's answer, before the
  // draft reads any.
  const bool quiet = !pass->back && !(step.last && step.captures && stageCaptures);
  const auto exchange = [remote = remote_, pass, held = std::move(held), lanes = std::move(lanes), quiet,
                         tree = decode ? decode->tree : metal::MetalBuffer{},
                         laneRows = decode ? step.buffers.laneRows : metal::MetalBuffer{}] {
    for (const Sequence &sequence : held) {
      remote->images(sequence.seq, sequence.images);
      for (uint32_t unit = 0; unit < sequence.lists.size(); ++unit)
        remote->table(sequence.seq, unit, sequence.lists[unit], sequence.checked);
      for (const QwenTargetStageSave &save : sequence.saves) remote->save(sequence.seq, save.state, save.tokens);
    }
    // A decode step's layout, which the draft's selector wrote on the device:
    // its rows' tree, and each lane's rows among them.
    std::vector<uint8_t> layout;
    if (!lanes.empty()) {
      const size_t treeBytes = size_t(pass->rows) * sizeof(SplashTreeRow);
      layout.resize(treeBytes + lanes.size() * sizeof(split::StageLane));
      std::memcpy(layout.data(), tree.contents(), treeBytes);
      const auto *rows = static_cast<const SplashLaneRows *>(laneRows.contents());
      for (size_t lane = 0; lane < lanes.size(); ++lane) {
        const split::StageLane entry{lanes[lane].seq, lanes[lane].pos, rows[lane].first, rows[lane].rows};
        std::memcpy(layout.data() + treeBytes + lane * sizeof entry, &entry, sizeof entry);
      }
      pass->layout = layout;
    }
    if (!(quiet ? remote->post(*pass) : remote->pass(*pass)))
      std::fprintf(stderr, "The split's stage: %s\n", remote->lost().c_str());
    pass->layout = {};
  };
  if (decode && decodeHop_)
    *decodeHop_ = {step.graph.cut(), exchange};
  else
    step.graph.host(exchange);
  return pass->back != 0;
}

} // namespace splash::model
