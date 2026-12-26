#include "metal/abi/LatentExperts.h"

// NemoChonk's routed experts in the GGUF grid formats on Apple7/8 (M1/M2), for the steps latent_gguf.metal gives its
// column tile: its bindings, with grids of the LATENT_GGUF_STAGED splits. A core there has an 8 KiB cache, which the
// tables of the grids overrun as constants (IQ2_S's has 16 KiB): each threadgroup copies its format's to its own
// memory. No product converts its input: the expansion's rows lie there as halves, and its results, the contraction's
// inputs, are halves too, where latent_gguf.metal's are bf16. Four rows whose routes name 26 experts took an M1 Pro
// 0.74 ms a layer in place of 1.29 in IQ2_S, 0.64 of 0.91 in IQ3_XXS and 0.73 of 0.95 in IQ2_XS; an M5 Pro gains
// nothing.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/latent_activation.h"
#include "metal/kernels/common/moe_matrix_tile.h"

template <class F> struct StagedGrid;
#define STAGED_GRID(F, grid)                                       \
  template <> struct StagedGrid<F> {                               \
    enum : uint { Words = sizeof(grid) / sizeof(uint2) };          \
    static uint2 word(uint at) { return grid.words[at]; }          \
  };
STAGED_GRID(FmtIQ2XXS, kIQ2XXSHalves)
STAGED_GRID(FmtIQ2XS, kIQ2XSHalves)
STAGED_GRID(FmtIQ2S, kIQ2SHalves)
STAGED_GRID(FmtIQ3XXS, kIQ3XXSHalves)
STAGED_GRID(FmtIQ3S, kIQ3SHalves)

// The sign bits of four elements, element i's at bit i of `bits`, over two halves a word.
inline uint2 staged_signs(uint bits) {
  return uint2((bits & 1u) << 15 | (bits & 2u) << 30, (bits & 4u) << 13 | (bits & 8u) << 28);
}
// Those of a chunk's elements 0..3 (`four` 0) or 4..7 (1).
template <class F> inline uint2 chunk_signs(typename F::Chunk q, uint four) {
  if constexpr (is_same_v<F, FmtIQ3S>) return staged_signs(q >> (16u + 4u * four));
  else return (uint2(q.signs >> (2u * four), q.signs >> (2u * four + 4u)) & 0x00010001u) << 15;   // quant_xxs_negated
}

// A group's 32 weights over their scales, v[i] elements 4i..4i+3, and the scales of its first and last 16.
template <class F>
inline float2 staged_group(typename F::Payload w, typename F::Meta m, threadgroup const uint2 *grid,
                           threadgroup const uint2 *signs, thread half4 (&v)[8]) {
  if constexpr (is_same_v<F, FmtIQ2S> || is_same_v<F, FmtIQ2XS>) {
#pragma unroll
    for (uint l = 0; l < 4; ++l) {   // entry l: elements 8l..8l+7
      uint entry, sign;
      if constexpr (is_same_v<F, FmtIQ2S>) {
        entry = ((w.a.x >> (8u * l)) & 0xFFu) | ((uint(w.b) >> (2u * l)) & 3u) << 8;
        sign = w.a.y >> (8u * l);
      } else {
        const uint q = ((l < 2 ? w.a.x : w.a.y) >> (16u * (l & 1u))) & 0xFFFFu;
        entry = q & 511u;
        sign = quant_signs7(q >> 9);
      }
      const uint4 halves = *reinterpret_cast<threadgroup const uint4 *>(grid + 2u * entry) ^
                           uint4(signs[sign & 15u], signs[(sign >> 4) & 15u]);
      v[2 * l] = as_type<half4>(halves.xy);
      v[2 * l + 1] = as_type<half4>(halves.zw);
    }
    if constexpr (is_same_v<F, FmtIQ2S>) return quant_iq2_coef(m, uint(w.b) >> 8).s;
    else return quant_iq2_coef(m, w.b).s;
  } else {
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const auto q = F::chunk(w, c);
      const uint2 words = F::words(q);
      v[c] = as_type<half4>(grid[words.x] ^ chunk_signs<F>(q, 0u));
      v[4 + c] = as_type<half4>(grid[words.y] ^ chunk_signs<F>(q, 1u));
    }
    return F::coef(m, F::chunk(w, 0)).s;
  }
}

// Each row's sum over the groups [begin, end) of `column`: a group's first and last 16 products in two fp32 chains in
// element order, each times its scale once. A row's bits do not depend on the other rows or on Rows.
template <class F, ushort Rows, class Input>
inline void staged_dot(Input x, uint rows, uint inputs, MoeGgufSegment s, uint column, uint begin, uint end,
                       threadgroup const uint2 *grid, threadgroup const uint2 *signs, thread float (&sums)[Rows]) {
  const uint groups = inputs / 32u, units = groups / F::MetaGroups;
  const uint tile = column / QUANT_TILE_ROWS, row = column % QUANT_TILE_ROWS;
  device uchar *w0 = s.w0 + (ulong(tile) * groups * QUANT_TILE_ROWS + row) * F::P0;
  device uchar *w1 = s.w1 + (ulong(tile) * groups * QUANT_TILE_ROWS + row) * F::P1;
  device uchar *meta = s.meta + (ulong(tile) * units * QUANT_TILE_ROWS + row) * F::MetaBytes;
  const auto load = [&](uint g) {
    return F::load(w0 + ulong(g) * QUANT_TILE_ROWS * F::P0, w1 + ulong(g) * QUANT_TILE_ROWS * F::P1);
  };
  const auto loadMeta = [&](uint g) {
    return F::loadMeta(meta + ulong(g / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  };
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  typename F::Payload w = load(begin);
  typename F::Meta m = loadMeta(begin);
  for (uint g = begin; g < end; ++g) {
    half4 v[8];
    const float2 scale = staged_group<F>(w, m, grid, signs, v);
    if (g + 1 < end) {
      w = load(g + 1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups) m = loadMeta(g + 1);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (Rows > 2 && r >= rows) break;
      float low = 0.0f, high = 0.0f;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const float4 xl = float4(x(r, g * 8 + c)), xh = float4(x(r, g * 8 + 4 + c));
        const float4 wl = float4(v[c]), wh = float4(v[4 + c]);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          low = low + wl[i] * xl[i];
          high = high + wh[i] * xh[i];
        }
      }
      sums[r] += low * scale.x + high * scale.y;
    }
  }
}

// Grouped: tiles of up to four routes of one expert (latent_group), grid (outputs * split / 256, tiles). Else route
// g.y alone, whose expert `routes` names, grid (outputs * split / 256, routes).
template <class F, bool Up, bool Grouped>
inline void latent_staged(device bfloat *x, device uchar *w0, device uchar *w1, device uchar *meta,
                          device const uint *grouped, device const uint4 *tiles, device bfloat *y, uint2 g, uint tid,
                          threadgroup uint2 *grid, threadgroup uint2 *signs, threadgroup half4 *staged,
                          threadgroup float4 *parts) {
  constexpr uint Split = Up ? LATENT_GGUF_STAGED_EXPAND_SPLIT : LATENT_GGUF_STAGED_CONTRACT_SPLIT;
  constexpr uint Inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN, Outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  constexpr uint Columns = 256u / Split, Groups = Inputs / 32u / Split, Row = Inputs / 4;
  uint expert, count = 1, routes[4] = {g.y, g.y, g.y, g.y};
  if constexpr (Grouped) {
    if (g.y >= tiles[0].y) return;
    const uint4 tile = tiles[2 + g.y];   // expert, first grouped route, routes
    expert = tile.x;
    count = tile.z;
#pragma unroll
    for (uint r = 0; r < 4; ++r) routes[r] = grouped[tile.y + min(r, count - 1u)];
  } else {
    expert = grouped[g.y];
  }
  const auto hidden = [&](uint r) { return reinterpret_cast<device const half4 *>(x + ulong(routes[r]) * Inputs); };
  for (uint i = tid; i < StagedGrid<F>::Words; i += 256) grid[i] = StagedGrid<F>::word(i);
  if (tid < 16) signs[tid] = staged_signs(tid);
  if constexpr (Up) {
    // Exact but below 2^-17, where they round by at most 2^-25, and past half's range, at whose end they stay.
    for (uint i = tid; i < count * Row; i += 256) {
      device const bfloat *latent = x + ulong(routes[i / Row] / LATENT_ROUTES) * Inputs;
      staged[i] = half4(clamp(float4(reinterpret_cast<device const bfloat4 *>(latent)[i % Row]), -65504.0f, 65504.0f));
    }
  } else if (count == 1) {
    for (uint i = tid; i < Row; i += 256) staged[i] = hidden(0)[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s =
      moe_gguf_planes(kQuantFormats[F::Id], F::Id, w0, w1, meta, ulong(expert) * Outputs, Inputs / 32u);
  const uint part = tid / Columns, lane = tid % Columns, column = g.x * Columns + lane;
  const auto input = [&](ushort r, uint i) { return Up ? staged[r * Row + i] : hidden(r)[i]; };
  const uint begin = part * Groups, end = begin + Groups;
  float4 total = 0.0f;
  if (!Grouped || count == 1) {
    float sums[1];
    staged_dot<F, 1>([&](ushort, uint i) { return staged[i]; }, 1u, Inputs, s, column, begin, end, grid, signs, sums);
    total.x = sums[0];
  } else if (count == 2) {
    float sums[2];
    staged_dot<F, 2>(input, 2u, Inputs, s, column, begin, end, grid, signs, sums);
    total.xy = float2(sums[0], sums[1]);
  } else {
    float sums[4];
    staged_dot<F, 4>(input, count, Inputs, s, column, begin, end, grid, signs, sums);
    total = float4(sums[0], sums[1], sums[2], sums[3]);
  }
  if constexpr (Split > 1) {
    parts[tid] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part) return;
    for (uint i = 1; i < Split; ++i) total += parts[i * Columns + lane];
  }
  for (uint r = 0; r < count; ++r) {
    const ulong at = ulong(routes[r]) * Outputs + column;
    if constexpr (Up) reinterpret_cast<device half *>(y)[at] = half(clamped_square(total[r]));
    else y[at] = bfloat(total[r]);
  }
}

template <class F, bool Up>
kernel void latent_gguf_staged_one(device bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                                   device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                                   device const uint *experts [[buffer(4)]], device bfloat *y [[buffer(5)]],
                                   uint2 g [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup uint2 grid[StagedGrid<F>::Words];
  threadgroup uint2 signs[16];
  threadgroup half4 staged[Up ? LATENT_WIDTH / 4 : LATENT_HIDDEN / 4];
  threadgroup float4 parts[256];
  latent_staged<F, Up, false>(x, w0, w1, meta, experts, nullptr, y, g, tid, grid, signs, staged, parts);
}

template <class F, bool Up>
kernel void latent_gguf_staged_few(device bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                                   device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                                   device const uint *grouped_routes [[buffer(4)]],
                                   device const uint4 *tile_descs [[buffer(5)]], device bfloat *y [[buffer(6)]],
                                   uint2 g [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup uint2 grid[StagedGrid<F>::Words];
  threadgroup uint2 signs[16];
  threadgroup half4 staged[Up ? 4 * LATENT_WIDTH / 4 : LATENT_HIDDEN / 4];
  threadgroup float4 parts[256];
  latent_staged<F, Up, true>(x, w0, w1, meta, grouped_routes, tile_descs, y, g, tid, grid, signs, staged, parts);
}

#define LATENT_GGUF_STAGED_PASS(F, f, up, pass)                                                          \
  template [[host_name("latent_gguf_" pass "_staged_one_" f)]] kernel decltype(latent_gguf_staged_one<F, up>) \
      latent_gguf_staged_one<F, up>;                                                                     \
  template [[host_name("latent_gguf_" pass "_staged_few_" f)]] kernel decltype(latent_gguf_staged_few<F, up>) \
      latent_gguf_staged_few<F, up>;
#define LATENT_GGUF_STAGED(F, f) \
  LATENT_GGUF_STAGED_PASS(F, f, true, "expand") LATENT_GGUF_STAGED_PASS(F, f, false, "contract")
LATENT_GGUF_STAGED(FmtIQ2XXS, "iq2xxs")
LATENT_GGUF_STAGED(FmtIQ2XS, "iq2xs")
LATENT_GGUF_STAGED(FmtIQ2S, "iq2s")
LATENT_GGUF_STAGED(FmtIQ3XXS, "iq3xxs")
LATENT_GGUF_STAGED(FmtIQ3S, "iq3s")
