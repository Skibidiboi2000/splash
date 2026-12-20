#include "model/GgufTarget.hpp"
#include "model/GgufPreparation.hpp"

#include <algorithm>
#include <cstdio>
#include <regex>
#include <set>
#include <string>

namespace splash::model {
std::vector<std::filesystem::path> findTargetGgufs(const std::filesystem::path &directory) {
  std::vector<std::filesystem::path> found;
  std::error_code error;
  for (const auto &entry : std::filesystem::directory_iterator(directory, error))
    if (entry.path().extension() == ".gguf") found.push_back(entry.path());
  if (error) throw GgufError("cannot list target directory: " + directory.string());
  if (found.empty()) throw GgufError("target directory holds no GGUF: " + directory.string());
  if (found.size() == 1) return found;
  // A split GGUF is the parts of one name, NAME-0000K-of-0000N.gguf, K = 1..N,
  // as the installer holds it (upstream.split_order); any other second file is
  // an error. Of one name, name order is split order.
  std::sort(found.begin(), found.end());
  const std::regex part(R"((.*)-(\d{5})-of-(\d{5})\.gguf)");
  const std::string notSplit =
      "target directory holds more than one GGUF, and not the parts of one split GGUF: " + directory.string();
  struct Part {
    std::string name;
    unsigned long number, count;
  };
  std::vector<Part> parts;
  std::set<std::string> names;
  for (const std::filesystem::path &path : found) {
    std::smatch match;
    const std::string file = path.filename().string();
    if (!std::regex_match(file, match, part)) throw GgufError(notSplit);
    parts.push_back({match[1], std::stoul(match[2]), std::stoul(match[3])});
    names.insert(parts.back().name);
  }
  if (names.size() > 1) {
    std::string listed;
    for (const std::string &name : names) listed += (listed.empty() ? "" : ", ") + name;
    throw GgufError("target directory mixes the parts of several split GGUFs (" + listed +
                    "); a split GGUF is the parts of one name, NAME-0000K-of-0000N.gguf: " + directory.string());
  }
  for (size_t index = 0; index < parts.size(); ++index)
    if (parts[index].number != index + 1 || parts[index].count != parts.size()) throw GgufError(notSplit);
  return found;
}

GgufTargetLoader::GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                   const std::vector<std::filesystem::path> &paths, const GgufTargetPlan &plan,
                                   SparseRowStoreOptions table, ExpertStoreOptions experts,
                                   gguf::Float16Weights weights)
    : GgufTargetLoader(backend, images, std::make_shared<Planned>(paths), plan, std::move(table), experts, weights) {}

GgufTargetLoader::GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                   std::shared_ptr<Planned> planned, const GgufTargetPlan &plan,
                                   SparseRowStoreOptions table, ExpertStoreOptions experts,
                                   gguf::Float16Weights weights)
    : TargetImages(backend, images, std::shared_ptr<std::vector<gguf::Image>>(planned, &planned->images),
                   [planned] { planned->source.checkUnchanged(); },
                   {plan.layerLo, plan.layerHi ? plan.layerHi : plan.layerImages}, plan.firstMoeLayer,
                   std::move(table), experts, weights),
      planned_(std::move(planned)), layerLo_(plan.layerLo), layerHi_(plan.layerHi ? plan.layerHi : plan.layerImages) {
  const gguf::PlanOptions options = readingValues(planOptions());
  std::vector<gguf::Image> every = plan.images(planned_->source.file(), options);
  std::fprintf(stderr, "DEBUG window lo=%u hi=%u images=%zu", layerLo_, layerHi_, every.size());
  for (const gguf::Image &image : every)
    for (const gguf::Fill &fill : image.fills)
      if (fill.bytes.size() == 56) std::fprintf(stderr, " DESC %s @%llu %02x%02x", image.name.c_str(), (unsigned long long)fill.offset, fill.bytes[0], fill.bytes[1]);
  std::fprintf(stderr, "\n");
  if (layerLo_ == 0 && layerHi_ == plan.layerImages) {
    planned_->images = std::move(every);
    return;
  }
  // A stage holds layers [layerLo, layerHi): its own layer images, then (a
  // head's) the head's, the embedding's and the table's as they are.
  const size_t tail = plan.withTail ? every.size() - plan.layerImages : 0;
  planned_->images.reserve(size_t(layerHi_ - layerLo_) + tail);
  for (uint32_t index = layerLo_; index < layerHi_; ++index)
    planned_->images.push_back(std::move(every[index]));
  for (size_t index = plan.layerImages; index < plan.layerImages + tail; ++index)
    planned_->images.push_back(std::move(every[index]));
}

std::optional<TargetImages::StreamedTable> GgufTargetLoader::streamTable() const {
  const gguf::Image *plan = tablePlan();
  if (!plan || !plan->streamedRows) return std::nullopt;
  const gguf::StreamedRows &rows = *plan->streamedRows;
  const WeightSource &source = file().source(rows.file);
  // The file the metadata was parsed from, unwritten since.
  source.checkUnchanged();
  return StreamedTable{
      std::make_shared<SparseRowStore>(SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, rows.offset},
                                       openRowReader(std::shared_ptr<const WeightSource>(planned_, &source)),
                                       tableOptions()),
      rows.format, tableRecord(*plan)};
}

} // namespace splash::model
