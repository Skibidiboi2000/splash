#include "model/GgufLowBit.hpp"

#include "metal/abi/QuantFormat.h"
#include "metal/abi/QuantTables.h"
#include "model/GgufFile.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace splash::model::gguf {
namespace {

constexpr uint32_t kQ8_0 = 8, kQ4K = 12, kIQ2XXS = 16, kIQ2XS = 17, kIQ3XXS = 18, kIQ3S = 21, kIQ2S = 22, kIQ4XS = 23,
                   kIQ1M = 29;
constexpr uint32_t kBlock = 256, kGroups = kBlock / 32, kIQ1MScaleOffset = 48;

template <class T> T load(const uint8_t *at) noexcept {
  T value;
  std::memcpy(&value, at, sizeof(value));
  return value;
}
float half(const uint8_t *at) noexcept { return static_cast<float>(load<__fp16>(at)); }

// Seven stored signs and the eighth, which makes their count even.
uint32_t signs7(uint32_t index) noexcept { return index | (uint32_t(std::popcount(index)) & 1u) << 7; }

// `count` magnitudes, the bytes of grid entry `entry`, times `scale`, bit i of `signs` negating the i-th.
void signedEntry(uint64_t entry, uint32_t count, uint32_t signs, float scale, float *values) noexcept {
  for (uint32_t i = 0; i < count; ++i) {
    const float value = scale * float(uint8_t(entry >> (8 * i)));
    values[i] = signs >> i & 1 ? -value : value;
  }
}

// The 32 values of group j of the block.
void decodeGroup(uint32_t type, const uint8_t *block, uint32_t j, float *values) {
  switch (type) {
  case kQ4K: {
    const uint8_t *scales = block + 4, *codes = block + 16 + j / 2 * 32;
    uint32_t scale, minimum;
    if (j < 4) {
      scale = scales[j] & 63u;
      minimum = scales[j + 4] & 63u;
    } else {
      scale = (scales[j + 4] & 15u) | (scales[j - 4] >> 6 << 4);
      minimum = (scales[j + 4] >> 4) | (scales[j] >> 6 << 4);
    }
    const float s = half(block) * float(scale), m = half(block + 2) * float(minimum);
    for (uint32_t k = 0; k < 32; ++k) values[k] = s * float(codes[k] >> (j % 2 * 4) & 15) - m;
    return;
  }
  case kIQ4XS: {
    const uint8_t *codes = block + 8 + j * 16;
    const uint32_t scale = (block[4 + j / 2] >> (4 * (j % 2)) & 15u) | (load<uint16_t>(block + 2) >> (2 * j) & 3u) << 4;
    const float s = half(block) * float(int(scale) - 32);
    for (uint32_t k = 0; k < 32; ++k)
      values[k] = s * float(kIQ4NLValues[k < 16 ? codes[k] & 15 : codes[k - 16] >> 4]);
    return;
  }
  case kIQ3S: {
    const uint8_t *index = block + 2 + 8 * j, *signs = block + 74 + 4 * j;
    const uint32_t high = block[66 + j];
    const float s = half(block) * float(1 + 2 * (block[106 + j / 2] >> (4 * (j % 2)) & 15));
    for (uint32_t i = 0; i < 8; ++i)
      signedEntry(kIQ3SGrid[index[i] | (high >> i & 1) << 8], 4, signs[i / 2] >> (4 * (i % 2)), s, values + 4 * i);
    return;
  }
  case kIQ3XXS: {
    const uint8_t *index = block + 2 + 8 * j;
    const auto word = load<uint32_t>(block + 66 + 4 * j);
    const float s = half(block) * (0.5f + float(word >> 28)) * 0.5f;
    for (uint32_t i = 0; i < 8; ++i)
      signedEntry(kIQ3XXSGrid[index[i]], 4, signs7(word >> (7 * (i / 2)) & 127) >> (4 * (i % 2)), s, values + 4 * i);
    return;
  }
  case kIQ2XXS: {
    const uint8_t *index = block + 2 + 8 * j;
    const auto word = load<uint32_t>(index + 4);
    const float s = half(block) * (0.5f + float(word >> 28)) * 0.25f;
    for (uint32_t l = 0; l < 4; ++l)
      signedEntry(kIQ2XXSGrid[index[l]], 8, signs7(word >> (7 * l) & 127), s, values + 8 * l);
    return;
  }
  case kIQ2XS:
  case kIQ2S: {
    const uint32_t scales = block[(type == kIQ2XS ? 66 : 74) + j];
    const float s[2] = {half(block) * (0.5f + float(scales & 15)) * 0.25f,
                        half(block) * (0.5f + float(scales >> 4)) * 0.25f};
    for (uint32_t l = 0; l < 4; ++l) {
      if (type == kIQ2XS) {
        const uint32_t word = load<uint16_t>(block + 2 + 8 * j + 2 * l);
        signedEntry(kIQ2XSGrid[word & 511], 8, signs7(word >> 9), s[l / 2], values + 8 * l);
      } else {
        const uint8_t *index = block + 2 + 4 * j;
        signedEntry(kIQ2SGrid[index[l] | (uint32_t(block[66 + j]) >> (2 * l) & 3) << 8], 8, index[32 + l], s[l / 2],
                    values + 8 * l);
      }
    }
    return;
  }
  case kIQ1M: {
    std::array<uint16_t, 4> scales;
    std::memcpy(scales.data(), block + kIQ1MScaleOffset, sizeof(scales));
    uint16_t bits = 0;
    for (uint32_t i = 0; i < 4; ++i) bits |= uint16_t(scales[i] >> 12 << (4 * i));
    const float d = float(std::bit_cast<__fp16>(bits));
    for (uint32_t l = 0; l < 4; ++l) {
      const uint32_t high = block[32 + 2 * j + l / 2] >> (4 * (l % 2)) & 15;
      const uint32_t entry = kIQ1SGrid[block[4 * j + l] | (high & 7) << 8];
      const float s = d * float(2 * (scales[j / 2] >> (6 * (j % 2) + 3 * (l / 2)) & 7) + 1);
      for (uint32_t k = 0; k < 8; ++k)
        values[8 * l + k] =
            s * (float(int(entry >> (8 * (k % 4) + 4 * (k / 4)) & 15) - 1) + (high & 8 ? -0.125f : 0.125f));
    }
    return;
  }
  default:
    throw std::invalid_argument("not a low-bit GGUF type: " + ggmlTypeName(type));
  }
}

// gguf_xxs_word of kernels/shared/gguf_repack.metal.
void packXxsWord(const uint8_t *from, uint8_t *to) {
  uint32_t native, word = 0;
  std::memcpy(&native, from, 4);
  for (uint32_t l = 0; l < 4; ++l) {
    const uint32_t signs = signs7(native >> (7 * l) & 127);
    uint32_t bit = native >> (28 + l) & 1;
    word |= bit << l;
    for (uint32_t step = 1; step < 8; ++step) {
      bit ^= signs >> (step < 4 ? 2 * step : 2 * step - 7) & 1;
      word |= bit << (4 * step + l);
    }
  }
  std::memcpy(to, &word, 4);
}

} // namespace

bool lowBitType(uint32_t type) noexcept { return type == kQ4K || type == kIQ4XS || gridFormat(type).has_value(); }

void decodeLowBitRow(uint32_t type, const uint8_t *row, float *values, uint32_t columns) {
  if (!lowBitType(type) || columns % kBlock) throw std::invalid_argument("invalid low-bit GGUF row");
  const uint32_t blockBytes = ggmlTypeTraits(type)->blockBytes;
  for (uint32_t b = 0; b < columns / kBlock; ++b)
    for (uint32_t j = 0; j < kGroups; ++j)
      decodeGroup(type, row + uint64_t{b} * blockBytes, j, values + b * kBlock + j * 32);
}

std::optional<uint32_t> gridFormat(uint32_t type) noexcept {
  switch (type) {
  case kIQ1M: return GGUF_FMT_IQ1M;
  case kIQ2XXS: return GGUF_FMT_IQ2XXS;
  case kIQ2XS: return GGUF_FMT_IQ2XS;
  case kIQ2S: return GGUF_FMT_IQ2S;
  case kIQ3XXS: return GGUF_FMT_IQ3XXS;
  case kIQ3S: return GGUF_FMT_IQ3S;
  default: return std::nullopt;
  }
}

std::optional<uint32_t> planeFormat(uint32_t type) noexcept {
  switch (type) {
  case kQ4K: return GGUF_FMT_Q4K;
  case kIQ4XS: return GGUF_FMT_IQ4XS;
  case kQ8_0: return GGUF_FMT_Q80;
  default: return gridFormat(type);
  }
}

void quantizeQ8Row(const float *values, uint8_t *row, uint32_t columns) {
  for (uint32_t b = 0; b < columns / 32; ++b, values += 32, row += 34) {
    float largest = 0;
    for (uint32_t k = 0; k < 32; ++k) largest = std::max(largest, std::fabs(values[k]));
    const __fp16 scale = static_cast<__fp16>(largest / 127.0f);
    std::memcpy(row, &scale, sizeof(scale));
    const float inverse = scale > 0 ? 1.0f / float(scale) : 0.0f;
    for (uint32_t k = 0; k < 32; ++k)
      row[2 + k] = uint8_t(int8_t(std::clamp(std::lround(values[k] * inverse), -127L, 127L)));
  }
}

void packRow(uint32_t format, const uint8_t *row, uint32_t index, uint32_t columns, uint8_t *plane0, uint8_t *plane1,
             uint8_t *meta) {
  const QuantFormat &f = kQuantFormats[format];
  const uint32_t groups = f.meta_groups, blocks = columns / (32 * groups);
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *block = row + uint64_t{b} * f.block_bytes;
    for (uint32_t j = 0; j < groups; ++j) {
      const uint64_t at = quant_tile_index(index, b * groups + j, blocks * groups);
      uint8_t *p0 = plane0 + at * f.plane0_bytes, *p1 = f.plane1_bytes ? plane1 + at * f.plane1_bytes : nullptr;
      switch (format) {
      case GGUF_FMT_Q4K:
      case GGUF_FMT_IQ4XS: {
        // Word c: slots 8c.., Q4_K's as pairs (the even ones at bits 4p, the odd at 16 + 4p), IQ4_XS's in order.
        std::array<uint8_t, 32> slots;
        for (uint32_t k = 0; k < 32; ++k)
          slots[quant_slot(k)] = format == GGUF_FMT_Q4K ? block[16 + j / 2 * 32 + k] >> (j % 2 * 4) & 15
                                                        : block[8 + 16 * j + k % 16] >> (k / 16 * 4) & 15;
        for (uint32_t c = 0; c < 4; ++c) {
          uint32_t word = 0;
          for (uint32_t i = 0; i < 8; ++i)
            word |= uint32_t(slots[8 * c + i]) << (format == GGUF_FMT_Q4K ? (i & 1) * 16 + 4 * (i >> 1) : 4 * i);
          std::memcpy(p0 + 4 * c, &word, 4);
        }
        break;
      }
      case GGUF_FMT_Q80:
        for (uint32_t k = 0; k < 32; ++k) p0[quant_slot(k)] = block[2 + k];
        break;
      case GGUF_FMT_IQ1M:
        std::memcpy(p0, block + 4 * j, 4);
        std::memcpy(p1, block + 32 + 2 * j, 2);
        break;
      case GGUF_FMT_IQ2XXS:
        for (uint32_t h = 0; h < 2; ++h) p0[2 * h] = block[2 + 8 * j + h], p0[2 * h + 1] = block[4 + 8 * j + h];
        packXxsWord(block + 6 + 8 * j, p0 + 4);
        break;
      case GGUF_FMT_IQ2XS:
        std::memcpy(p0, block + 2 + 8 * j, 8);
        p1[0] = block[66 + j];
        break;
      case GGUF_FMT_IQ2S:
        std::memcpy(p0, block + 2 + 4 * j, 4);
        std::memcpy(p0 + 4, block + 34 + 4 * j, 4);
        p1[0] = block[66 + j];
        p1[1] = block[74 + j];
        break;
      case GGUF_FMT_IQ3XXS:
        for (uint32_t c = 0; c < 4; ++c) p0[2 * c] = block[2 + 8 * j + c], p0[2 * c + 1] = block[6 + 8 * j + c];
        packXxsWord(block + 66 + 4 * j, p0 + 8);
        break;
      case GGUF_FMT_IQ3S: {
        // Word c: the grid indices of elements 4c.. and 16 + 4c.., the signs of the two, their ninth bits, the scale.
        const uint8_t *grid = block + 2 + 8 * j;
        const uint32_t high = block[66 + j], scale = block[106 + j / 2] >> (4 * (j % 2)) & 15u;
        std::array<uint8_t, 32> slots;
        for (uint32_t k = 0; k < 32; ++k) slots[quant_slot(k)] = block[74 + 4 * j + k / 8] >> (k % 8) & 1;
        for (uint32_t c = 0; c < 4; ++c) {
          uint32_t signs = 0;
          for (uint32_t i = 0; i < 8; ++i) signs |= uint32_t(slots[8 * c + i]) << i;
          const uint32_t word = grid[c] | uint32_t(grid[4 + c]) << 8 | signs << 16 | (high >> c & 1) << 24 |
                                (high >> (4 + c) & 1) << 25 | scale << 26;
          std::memcpy(p0 + 4 * c, &word, 4);
        }
        break;
      }
      default: throw std::invalid_argument("not a format of planeFormat");
      }
    }
    // A meta unit is one block: its scale, and IQ1_M's four scale words.
    std::memcpy(meta + quant_tile_index(index, b, blocks) * f.meta_bytes,
                block + (format == GGUF_FMT_IQ1M ? kIQ1MScaleOffset : 0), f.meta_bytes);
  }
}

} // namespace splash::model::gguf
