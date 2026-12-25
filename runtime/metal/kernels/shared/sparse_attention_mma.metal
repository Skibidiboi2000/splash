// The sparse attention's scoring and its attention over the chosen keys on
// Apple7/8 (M1 and M2), whose GPUs run a matmul2d of the Metal library
// (sparse_select.metal) at a quarter of what their simdgroup matrices reach. The
// bindings and results are sparse_select.metal's, up to the order of the fp32 sums.
//
// Keys and values are FP8: a code's bits, moved, are its value over 256 as a half,
// subnormals too, so that a lane loads the two codes of its operand from the cache
// and hands them to the matrix unit, without staging a key in threadgroup memory.
// The codes' power-of-two scales, the 256 and the queries' own scale go into the
// fp32 results. Queries enter as halves scaled to a peak of 256 to 512, which
// holds an FP8 query exactly.
#include "metal/abi/SparseSelect.h"
#include "metal/kernels/common/sgmatrix.h"

namespace {

inline half2 code_halves(uchar2 codes) {
  return as_type<half2>((short2(as_type<char2>(codes)) << 7) & short2(short(0xBFFF)));
}
constexpr constant float kCode = 256.0f;
inline float code_scale(uchar exponent) { return as_type<float>(uint(exponent) << 23); }

// What takes a row of the peak `peak` to halves, and back.
inline float2 half_scale(float peak) {
  const int e = peak > 0.0f ? clamp(ilogb(peak), -110, 110) - 8 : 0;
  return float2(ldexp(1.0f, -e), ldexp(1.0f, e));
}
inline float peak_of(float4 v) { const float4 a = abs(v); return max(max(a.x, a.y), max(a.z, a.w)); }

constexpr constant uint kScoreRows = 8;
constexpr constant uint kScoreStride = SPARSE_INDEX_WIDTH + 4; // spreads the rows over the memory's banks

// One simdgroup's keys [first, last) of a group's, eight at a time and three of four left to the others: two query
// rows of four heads fill a matrix.
template <uint Tiles>
inline void score_keys(threadgroup const half *q, threadgroup const float *w, device const uchar *keys,
                       device const uchar *key_scales, device const uint *pages, device float *scores,
                       uint score_stride, uint slot_bias, uint rows, uint first, uint last, uint lane, uint sg) {
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  float weight[Tiles];
#pragma unroll
  for (uint i = 0; i < Tiles; ++i) weight[i] = w[8 * i + fm];
  for (uint key0 = first + 8 * sg; key0 < last; key0 += 32) {
    const uint key = key0 + fn;
    const bool2 live(key < last, key + 1 < last);
    const uint2 slot(sparse_address(pages, (live.x ? key : key0) + slot_bias),
                     sparse_address(pages, (live.y ? key + 1 : key0) + slot_bias));
    device const uchar *a = keys + ulong(slot.x) * SPARSE_INDEX_WIDTH + fm;
    device const uchar *b = keys + ulong(slot.y) * SPARSE_INDEX_WIDTH + fm;
    float2 sum[Tiles];
#pragma unroll
    for (uint i = 0; i < Tiles; ++i) sum[i] = float2(0.0f);
#pragma unroll
    for (uint d = 0; d < SPARSE_INDEX_WIDTH; d += 8) {
      const half2 k = code_halves(uchar2(a[d], b[d]));
#pragma unroll
      for (uint i = 0; i < Tiles; ++i)
        sgmatrix::mma_acc<half>(
            sum[i], *reinterpret_cast<threadgroup const half2 *>(q + (8 * i + fm) * kScoreStride + d + fn), k);
    }
    const float2 scale(code_scale(key_scales[slot.x]), code_scale(key_scales[slot.y]));
#pragma unroll
    for (uint i = 0; i < Tiles; ++i) {
      // Lane bits 1 and 2 select the head of a row.
      float2 v = max(sum[i], float2(0.0f)) * weight[i];
      v += simd_shuffle_xor(v, 2);
      v += simd_shuffle_xor(v, 4);
      v *= scale;
      const uint row = 2 * i + (fm >> 2);
      if ((fm & 3) || row >= rows) continue;
      device float *out = scores + ulong(row) * score_stride + key;
      if (live.x) out[0] = v.x;
      if (live.y) out[1] = v.y;
    }
  }
}

// Scores the keys [first, last) for `rows` rows at `queries` and `weights`, into rows at `scores`.
inline void score_rows(device const bfloat *queries, device const bfloat *weights, device const uchar *keys,
                       device const uchar *key_scales, device const uint *pages, device float *scores,
                       uint score_stride, uint slot_bias, uint rows, uint first, uint last, uint lane, uint sg,
                       threadgroup half *q, threadgroup float *w) {
  constexpr float kInvSqrt = 1.0f / 22.627416997969522f;
  const uint tiles = (rows + 1) / 2;
  for (uint v = sg; v < 8 * tiles; v += 4) {
    const bool live = v < rows * SPARSE_INDEX_HEADS;
    const float4 x =
        live ? float4(reinterpret_cast<device const bfloat4 *>(queries + ulong(v) * SPARSE_INDEX_WIDTH)[lane]) : 0.0f;
    const float2 scale = half_scale(simd_max(peak_of(x)));
    *reinterpret_cast<threadgroup half4 *>(q + v * kScoreStride + 4 * lane) = half4(x * scale.x);
    if (!lane) w[v] = live ? float(weights[v]) * scale.y * (kInvSqrt * kCode) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#define SCORE_TILES(n) \
  score_keys<n>(q, w, keys, key_scales, pages, scores, score_stride, slot_bias, rows, first, last, lane, sg)
  switch (tiles) {
  case 1: return SCORE_TILES(1);
  case 2: return SCORE_TILES(2);
  case 3: return SCORE_TILES(3);
  default: return SCORE_TILES(4);
  }
#undef SCORE_TILES
}

} // namespace

// Grid {ceil(keys / p.splits), ceil(rows / 8)}, 128 threads: p.splits, a multiple of 32, is the keys a group scores.
kernel void sparse_token_scores_mma(device const bfloat *queries [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                    device const uchar *key_scales [[buffer(2)]],
                                    device const bfloat *weights [[buffer(3)]], device float *scores [[buffer(4)]],
                                    device const uint *pages [[buffer(5)]], constant SparseRows &p [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half q[kScoreRows * SPARSE_INDEX_HEADS * kScoreStride];
  threadgroup float w[kScoreRows * SPARSE_INDEX_HEADS];
  const uint row0 = group.y * kScoreRows, first = group.x * p.splits;
  if (row0 >= p.rows) return;
  const uint rows = min(kScoreRows, p.rows - row0), last = min(first + p.splits, p.first_position + row0 + rows);
  if (first >= last) return;
  const ulong from = ulong(row0) * SPARSE_INDEX_HEADS;
  score_rows(queries + from * SPARSE_INDEX_WIDTH, weights + from, keys, key_scales, pages,
             scores + ulong(row0) * p.score_stride, p.score_stride, p.slot_bias, rows, first, last, lane, sg, q, w);
}

// Rows of several lanes, each with a page table of its own: grid {ceil(most keys / p.splits), rows}.
kernel void sparse_token_scores_mma_batch(device const bfloat *queries [[buffer(0)]],
                                          device const uchar *keys [[buffer(1)]],
                                          device const uchar *key_scales [[buffer(2)]],
                                          device const bfloat *weights [[buffer(3)]],
                                          device float *scores [[buffer(4)]],
                                          constant SparseBatchRows &p [[buffer(5)]],
                                          constant ulong *page_tables [[buffer(6)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half q[kScoreRows * SPARSE_INDEX_HEADS * kScoreStride];
  threadgroup float w[kScoreRows * SPARSE_INDEX_HEADS];
  if (group.y >= p.total_rows) return;
  const SparseRowMeta row = p.row[group.y];
  const uint first = group.x * p.splits, last = min(first + p.splits, row.position + 1);
  if (first >= last) return;
  const ulong from = ulong(row.src_row) * SPARSE_INDEX_HEADS;
  score_rows(queries + from * SPARSE_INDEX_WIDTH, weights + from, keys, key_scales,
             reinterpret_cast<device const uint *>(page_tables[row.page_table]),
             scores + ulong(group.y) * p.score_stride, p.score_stride, p.slot_bias, 1, first, last, lane, sg, q, w);
}

namespace {

constexpr constant uint kQueryStride = SPARSE_MQA_WIDTH + 4;

struct MqaTile {
  alignas(16) half q[SPARSE_QUERY_HEADS * kQueryStride];
  alignas(16) float s[SPARSE_QUERY_HEADS * 32]; // a block's scores, then its probabilities
  uint slots[32];
  float back[SPARSE_QUERY_HEADS], most[SPARSE_QUERY_HEADS], sum[SPARSE_QUERY_HEADS], keep[SPARSE_QUERY_HEADS];
};

// One row's heads over its keys, or over a split's of them, in blocks of 32: a simdgroup scores eight keys, takes four
// heads' softmax and sums 64 columns of the values.
template <bool Split>
inline void mqa(device const bfloat *query, device const uchar *keys, device const uchar *key_scales,
                device const uchar *values, device const uchar *value_scales, device const uint *positions,
                device bfloat *output, device float *partials, device float2 *meta, device const uint *pages, uint end,
                uint splits_arg, uint slot_bias, uint2 group, uint lane, uint sg, threadgroup MqaTile &tile) {
  constexpr uint kHalf = SPARSE_MQA_WIDTH / 2;
  const uint split = Split ? group.x : 0u, splits = Split ? splits_arg : 1u, row = group.y, tid = sg * 32 + lane;
  const uint total = min(end, SPARSE_KEYS);
  const uint per_split = max(SPARSE_MQA_SPLIT_KEYS, ((total + splits - 1) / splits + 31u) & ~31u);
  const uint start = min(split * per_split, total), stop = min(start + per_split, total);
  if (start >= stop) {
    if constexpr (Split)
      if (tid < SPARSE_QUERY_HEADS)
        meta[(ulong(row) * splits + split) * SPARSE_QUERY_HEADS + tid] = float2(-INFINITY, 0.0f);
    return;
  }
  for (uint h = sg * 4; h < sg * 4 + 4; ++h) {
    device const bfloat4 *from = reinterpret_cast<device const bfloat4 *>(
        query + (ulong(row) * SPARSE_QUERY_HEADS + h) * SPARSE_MQA_WIDTH) + 2 * lane;
    const float4 x = float4(from[0]), y = float4(from[1]);
    const float2 scale = half_scale(simd_max(max(peak_of(x), peak_of(y))));
    threadgroup half4 *to = reinterpret_cast<threadgroup half4 *>(tile.q + h * kQueryStride) + 2 * lane;
    to[0] = half4(x * scale.x), to[1] = half4(y * scale.x);
    if (lane) continue;
    tile.back[h] = scale.y * (kCode / 16.0f);
    tile.most[h] = -INFINITY, tile.sum[h] = 0.0f;
  }
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  float2 out[2][8];
#pragma unroll
  for (uint c = 0; c < 8; ++c) out[0][c] = out[1][c] = float2(0.0f);

  device const uint *chosen = positions + ulong(row) * SPARSE_KEYS;
  for (uint j = start; j < stop; j += 32) {
    const uint block = min(32u, stop - j);
    if (tid < 32) {
      const uint at = j + (tid < block ? tid : 0u);
      tile.slots[tid] = sparse_address(pages, (end <= SPARSE_KEYS ? at : chosen[at]) + slot_bias);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint key = sg * 8 + fn;
    const uint2 slot(tile.slots[key], tile.slots[key + 1]);
    float2 score[2] = {float2(0.0f), float2(0.0f)};
#pragma unroll
    for (uint part = 0; part < 2; ++part) {
      device const uchar *a = keys + ulong(slot.x) * SPARSE_MQA_WIDTH + part * kHalf + fm;
      device const uchar *b = keys + ulong(slot.y) * SPARSE_MQA_WIDTH + part * kHalf + fm;
      float2 sum[2] = {float2(0.0f), float2(0.0f)};
#pragma unroll
      for (uint d = 0; d < kHalf; d += 8) {
        const half2 k = code_halves(uchar2(a[d], b[d]));
#pragma unroll
        for (uint i = 0; i < 2; ++i)
          sgmatrix::mma_acc<half>(
              sum[i],
              *reinterpret_cast<threadgroup const half2 *>(tile.q + (8 * i + fm) * kQueryStride + part * kHalf + d + fn),
              k);
      }
      const float2 scale(code_scale(key_scales[ulong(slot.x) * 2 + part]), code_scale(key_scales[ulong(slot.y) * 2 + part]));
      score[0] += sum[0] * scale;
      score[1] += sum[1] * scale;
    }
#pragma unroll
    for (uint i = 0; i < 2; ++i)
      *reinterpret_cast<threadgroup float2 *>(tile.s + (8 * i + fm) * 32 + key) = score[i] * tile.back[8 * i + fm];
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      const uint h = sg * 4 + i;
      const float s = lane < block ? tile.s[h * 32 + lane] : -INFINITY;
      const float before = tile.most[h], most = max(before, simd_max(s));
      const float probability = lane < block ? exp(s - most) : 0.0f, sum = simd_sum(probability);
      tile.s[h * 32 + lane] = float(bfloat(probability));
      if (lane) continue;
      const float keep = before == -INFINITY ? 0.0f : exp(before - most);
      tile.keep[h] = keep;
      tile.sum[h] = tile.sum[h] * keep + sum;
      tile.most[h] = most;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint i = 0; i < 2; ++i) {
      const float keep = tile.keep[8 * i + fm];
#pragma unroll
      for (uint c = 0; c < 8; ++c) out[i][c] *= keep;
    }
#pragma unroll
    for (uint t = 0; t < 32; t += 8) {
      const float2 scale(code_scale(value_scales[ulong(tile.slots[t + fn]) * 2 + sg / 2]),
                         code_scale(value_scales[ulong(tile.slots[t + fn + 1]) * 2 + sg / 2]));
      const float2 p[2] = {*reinterpret_cast<threadgroup const float2 *>(tile.s + fm * 32 + t + fn) * (scale * kCode),
                           *reinterpret_cast<threadgroup const float2 *>(tile.s + (8 + fm) * 32 + t + fn) * (scale * kCode)};
      device const uchar *from = values + ulong(tile.slots[t + fm]) * SPARSE_MQA_WIDTH + sg * 64 + fn;
#pragma unroll
      for (uint c = 0; c < 8; ++c) {
        const half2 v = code_halves(*reinterpret_cast<device const uchar2 *>(from + 8 * c));
        sgmatrix::mma_mixed<float, half>(out[0][c], p[0], v);
        sgmatrix::mma_mixed<float, half>(out[1][c], p[1], v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (Split) {
    const ulong at = (ulong(row) * splits + split) * SPARSE_QUERY_HEADS;
    if (tid < SPARSE_QUERY_HEADS) meta[at + tid] = float2(tile.most[tid], tile.sum[tid]);
#pragma unroll
    for (uint i = 0; i < 2; ++i)
#pragma unroll
      for (uint c = 0; c < 8; ++c)
        *reinterpret_cast<device float2 *>(partials + (at + 8 * i + fm) * SPARSE_MQA_WIDTH + sg * 64 + 8 * c + fn) = out[i][c];
  } else {
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
      const float inverse = 1.0f / tile.sum[8 * i + fm];
#pragma unroll
      for (uint c = 0; c < 8; ++c)
        *reinterpret_cast<device bfloat2 *>(output + (ulong(row) * SPARSE_QUERY_HEADS + 8 * i + fm) * SPARSE_MQA_WIDTH +
                                            sg * 64 + 8 * c + fn) = bfloat2(out[i][c] * inverse);
    }
  }
}

} // namespace

kernel void sparse_mqa_mma_fp8(device const bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                               device const uchar *key_scales [[buffer(2)]], device const uchar *values [[buffer(3)]],
                               device const uchar *value_scales [[buffer(4)]],
                               device const uint *positions [[buffer(5)]], device bfloat *output [[buffer(6)]],
                               device const uint *pages [[buffer(7)]], constant SparseRows &p [[buffer(8)]],
                               uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MqaTile tile;
  mqa<false>(query, keys, key_scales, values, value_scales, positions, output, nullptr, nullptr, pages,
             p.first_position + group.y + 1u, 1u, p.slot_bias, group, lane, sg, tile);
}

kernel void sparse_mqa_split_mma_fp8(device const bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                     device const uchar *key_scales [[buffer(2)]],
                                     device const uchar *values [[buffer(3)]],
                                     device const uchar *value_scales [[buffer(4)]],
                                     device const uint *positions [[buffer(5)]], device float *partials [[buffer(6)]],
                                     device float2 *meta [[buffer(7)]], device const uint *pages [[buffer(8)]],
                                     constant SparseRows &p [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MqaTile tile;
  mqa<true>(query, keys, key_scales, values, value_scales, positions, nullptr, partials, meta, pages,
            p.first_position + group.y + 1u, p.splits, p.slot_bias, group, lane, sg, tile);
}

kernel void sparse_mqa_mma_fp8_batch(device const bfloat *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
                                     device const uchar *key_scales [[buffer(2)]],
                                     device const uchar *values [[buffer(3)]],
                                     device const uchar *value_scales [[buffer(4)]],
                                     device const uint *positions [[buffer(5)]], device bfloat *output [[buffer(6)]],
                                     constant SparseBatchRows &p [[buffer(7)]],
                                     constant ulong *page_tables [[buffer(8)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MqaTile tile;
  const SparseRowMeta row = p.row[group.y];
  mqa<false>(query, keys, key_scales, values, value_scales, positions, output, nullptr, nullptr,
             reinterpret_cast<device const uint *>(page_tables[row.page_table]), row.position + 1u, 1u, p.slot_bias,
             group, lane, sg, tile);
}

kernel void sparse_mqa_split_mma_fp8_batch(device const bfloat *query [[buffer(0)]],
                                           device const uchar *keys [[buffer(1)]],
                                           device const uchar *key_scales [[buffer(2)]],
                                           device const uchar *values [[buffer(3)]],
                                           device const uchar *value_scales [[buffer(4)]],
                                           device const uint *positions [[buffer(5)]],
                                           device float *partials [[buffer(6)]], device float2 *meta [[buffer(7)]],
                                           constant SparseBatchRows &p [[buffer(8)]],
                                           constant ulong *page_tables [[buffer(9)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup MqaTile tile;
  const SparseRowMeta row = p.row[group.y];
  mqa<true>(query, keys, key_scales, values, value_scales, positions, nullptr, partials, meta,
            reinterpret_cast<device const uint *>(page_tables[row.page_table]), row.position + 1u, p.splits,
            p.slot_bias, group, lane, sg, tile);
}
