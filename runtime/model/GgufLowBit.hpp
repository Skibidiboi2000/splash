#pragma once

#include <cstdint>
#include <optional>

// The 256-element ggml blocks of the GSQ-RCO GGUFs on the CPU, for a loader
// that writes its images there (model/NemoChonk.mm): their fp32 values, and
// the grid formats' planes (metal/abi/QuantFormat.h).
namespace splash::model::gguf {

// Whether decodeLowBitRow reads ggml type `type`: Q4_K, IQ4_XS and the grid
// formats of gridFormat.
[[nodiscard]] bool lowBitType(uint32_t type) noexcept;

// GGML's values of one row of `columns` weights, a multiple of 256, at `row`.
void decodeLowBitRow(uint32_t type, const uint8_t *row, float *values, uint32_t columns);

// The GGUF_FMT_* of ggml type IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S.
[[nodiscard]] std::optional<uint32_t> gridFormat(uint32_t type) noexcept;

// Writes one native row of `columns` weights as row `index` of an image's
// planes, which hold whole tiles of QUANT_TILE_ROWS
// rows; plane1 may be null for a format without one.
void packGridRow(uint32_t format, const uint8_t *row, uint32_t index, uint32_t columns, uint8_t *plane0,
                 uint8_t *plane1, uint8_t *meta);

} // namespace splash::model::gguf
