#pragma once

#include "ops/PagedKv.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash::model {

// What a split's stage holds in the pages its head names: for each page the
// block of its sequence, which of the block's pages it is (0 the base, then
// its window unit's), how many of the block's rows were written, and
// whether the head's pool still has the page. A pass that would read rows the
// stage never wrote, or wrote for another place in a prompt, is refused here:
// its answer would be fluent and wrong.
class StagePages final {
public:
  explicit StagePages(uint32_t pages = 0) : pages_(pages) {}

  // The page is one of the head's pool now. std::invalid_argument past the
  // stage's own pool.
  void hold(uint32_t page) { at(page).held = true; }
  void cleared(uint32_t page) { at(page).rows = 0; }
  void copied(kv::PageCopy copy) {
    const Page from = at(copy.from);
    at(copy.to) = {from.block, from.unit, from.rows, true};
  }
  void released(uint32_t first, uint32_t count) {
    for (uint32_t page = first; page < std::min<uint64_t>(pages_.size(), uint64_t{first} + count); ++page)
      pages_[page] = {};
  }
  [[nodiscard]] bool anyHeld(uint32_t first, uint32_t count) const noexcept {
    for (uint32_t page = first; page < std::min<uint64_t>(pages_.size(), uint64_t{first} + count); ++page)
      if (pages_[page].held) return true;
    return false;
  }

  // Rows [begin, end) of the sequence with this page list, its blocks' pages
  // `unit`, were written.
  void wrote(std::span<const uint32_t> table, uint64_t begin, uint64_t end, uint32_t unit = 0) {
    for (uint64_t block = begin / kv::kPageTokens; block * kv::kPageTokens < end; ++block)
      at(table[block]) = {uint32_t(block), unit, uint32_t(std::min<uint64_t>(end - block * kv::kPageTokens, kv::kPageTokens)),
                          true};
  }
  // Why the list's pages do not hold the rows of a sequence from the block of
  // row `begin` to row `end`, or "".
  [[nodiscard]] std::string missing(std::span<const uint32_t> table, uint64_t end, uint64_t begin = 0,
                                    uint32_t unit = 0) const {
    for (uint64_t block = begin / kv::kPageTokens; block * kv::kPageTokens < end; ++block) {
      if (block >= table.size()) return "its page list ends at block " + std::to_string(block);
      const uint64_t rows = std::min<uint64_t>(end - block * kv::kPageTokens, kv::kPageTokens);
      if (table[block] >= pages_.size()) return "its page list has no page for block " + std::to_string(block);
      const Page &page = pages_[table[block]];
      if (page.block != block || page.unit != unit || page.rows < rows)
        return "page " + std::to_string(table[block]) + " does not hold block " + std::to_string(block);
    }
    return {};
  }

private:
  struct Page final {
    uint32_t block = 0;
    uint32_t unit = 0;
    uint32_t rows = 0;
    bool held = false;
  };
  Page &at(uint32_t page) {
    if (page >= pages_.size()) throw std::invalid_argument("the head named a page past the stage's pool");
    return pages_[page];
  }
  std::vector<Page> pages_;
};

} // namespace splash::model
