#include "metal/abi/LatentExperts.h"

// The column and matrix tiles sum a row's products in an order that must not
// depend on the other rows of its tile.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/latent_activation.h"
#include "metal/kernels/common/moe_matrix_tile.h"

// NemoChonk's routed experts in the GGUF grid formats, resident: each matrix
// is a bank of LATENT_EXPERTS experts in the planes of metal/abi/QuantFormat.h,
// expert e's rows from e * outputs on. The expansion ends in the clamped
// squared ReLU. Both passes read a route's input where it lies and write its
// output at the route's own place, so none needs gathered rows.
//
// Steps below 128 rows run the column tile, a lane a column: a row's result is
// the same bits in a tile of any number of rows. Longer chunks run the matrix
// tile, which sums in another order (kernels/common/quant_entries.h) and needs
// Apple10 or newer.
constant constexpr uint kLatentColumnRows = 4;

template <bool Up> constexpr uint latent_inputs() { return Up ? LATENT_WIDTH : LATENT_HIDDEN; }
template <bool Up> constexpr uint latent_outputs() { return Up ? LATENT_HIDDEN : LATENT_WIDTH; }

template <class F, bool Up>
inline MoeGgufSegment latent_segment(device uchar *w0, device uchar *w1, device uchar *meta, uint expert) {
  return moe_gguf_planes(kQuantFormats[F::Id], F::Id, w0, w1, meta, ulong(expert) * latent_outputs<Up>(),
                         latent_inputs<Up>() / 32u);
}

// The input of route `route`: the expansion's is its token's latent row, the
// contraction's the route's own hidden row.
template <bool Up> inline device bfloat *latent_input(device bfloat *x, uint route) {
  return x + ulong(Up ? route / LATENT_ROUTES : route) * latent_inputs<Up>();
}

template <bool Up> inline bfloat latent_output(float sum) {
  return Up ? bfloat(clamped_square(float(bfloat(sum)))) : bfloat(sum);
}

// A pass's threads over a column: each sums its part of K, and the first adds
// the parts in order, so the split is the same for one row and for a few.
template <bool Up> constexpr uint latent_split() {
  return Up ? LATENT_GGUF_EXPAND_SPLIT : LATENT_GGUF_CONTRACT_SPLIT;
}

template <class F, bool Up>
inline void latent_columns(device bfloat *x, MoeGgufSegment s, thread const uint *routes, uint rows, uint group,
                           uint tid, threadgroup half2 *table, threadgroup float4 *parts, device bfloat *out) {
  constexpr uint Split = latent_split<Up>(), Columns = 256u / Split, Groups = latent_inputs<Up>() / 32u / Split;
  static_assert(kLatentColumnRows == 4 && latent_inputs<Up>() / 32u % Split == 0, "a part is whole groups");
  const uint part = tid / Columns, lane = tid % Columns, column = group * Columns + lane;
  float sums[kLatentColumnRows];
  column_dot_rows<F, kLatentColumnRows>([&](uint row) { return latent_input<Up>(x, routes[row]); }, rows,
                                        latent_inputs<Up>(), s.w0, s.w1, s.meta, column, part * Groups,
                                        (part + 1u) * Groups, table, sums);
  float4 total(sums[0], sums[1], sums[2], sums[3]);
  if constexpr (Split > 1) {
    parts[tid] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part) return;
    for (uint i = 1; i < Split; ++i) total += parts[i * Columns + lane];
  }
  for (uint row = 0; row < rows; ++row)
    out[ulong(routes[row]) * latent_outputs<Up>() + column] = latent_output<Up>(total[row]);
}

// One row: route g.y, grid (outputs * split / 256, routes).
template <class F, bool Up>
kernel void latent_gguf_one(device bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                            device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                            device const uint *experts [[buffer(4)]], device bfloat *y [[buffer(5)]],
                            uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half2 table[kQuantPairTableEntries];
  threadgroup float4 parts[256];
  quant_pair_table<F>(table, tid, 256u);
  const uint route[kLatentColumnRows] = {g.y, 0u, 0u, 0u};
  latent_columns<F, Up>(x, latent_segment<F, Up>(w0, w1, meta, experts[g.y]), route, 1u, g.x, tid, table, parts, y);
}

// 2..127 rows: tiles of up to kLatentColumnRows routes of one expert
// (latent_group), grid (outputs * split / 256, tiles).
template <class F, bool Up>
kernel void latent_gguf_few(device bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                            device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                            device const uint *grouped_routes [[buffer(4)]],
                            device const uint4 *tile_descs [[buffer(5)]], device bfloat *y [[buffer(6)]],
                            uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half2 table[kQuantPairTableEntries];
  threadgroup float4 parts[256];
  if (g.y >= tile_descs[0].y) return;
  const uint4 desc = tile_descs[2 + g.y];   // expert, first grouped route, routes
  quant_pair_table<F>(table, tid, 256u);
  uint routes[kLatentColumnRows];
#pragma unroll
  for (uint row = 0; row < kLatentColumnRows; ++row) routes[row] = grouped_routes[desc.y + min(row, desc.z - 1u)];
  latent_columns<F, Up>(x, latent_segment<F, Up>(w0, w1, meta, desc.x), routes, desc.z, g.x, tid, table, parts, y);
}

// 128 rows and more: tiles of up to kMoeMatrixRows routes of one expert, a
// simdgroup 32 columns, grid (outputs / 64, tiles), 64 threads.
template <class F, bool Up>
kernel void latent_gguf_batch(device bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                              device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                              device const uint *grouped_routes [[buffer(4)]],
                              device const uint4 *tile_descs [[buffer(5)]], device bfloat *y [[buffer(6)]],
                              uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 table[kQuantPairTableEntries];
  alignas(16) threadgroup float2 scales[2][kMoeScaleStage];
  if (g.y >= tile_descs[0].y) return;
  const uint4 desc = tile_descs[2 + g.y];
  quant_pair_table<F>(table, tid, 64u);
  const uint column0 = g.x * 64u + sg * GGUF_COLUMN_COLUMNS;
  device const uint *routes = grouped_routes + desc.y;
  MoeMatrixSums sums;
  moe_matrix_sums<F>([&](uint row) { return latent_input<Up>(x, routes[row]); }, desc.z, latent_inputs<Up>(),
                     latent_segment<F, Up>(w0, w1, meta, desc.x), column0, table, scales[sg], ushort(lane), sums);
  moe_matrix_elements(desc.z, ushort(lane), sums, [&](uint row, uint column, float v) {
    y[ulong(routes[row]) * latent_outputs<Up>() + column0 + column] = latent_output<Up>(v);
  });
}

#define LATENT_GGUF_PASS(F, f, up, pass)                                                                          \
  template [[host_name("latent_gguf_" pass "_one_" f)]] kernel decltype(latent_gguf_one<F, up>)                   \
      latent_gguf_one<F, up>;                                                                                     \
  template [[host_name("latent_gguf_" pass "_few_" f)]] kernel decltype(latent_gguf_few<F, up>)                   \
      latent_gguf_few<F, up>;                                                                                     \
  template [[host_name("latent_gguf_" pass "_batch_" f)]] kernel decltype(latent_gguf_batch<F, up>)               \
      latent_gguf_batch<F, up>;
#define LATENT_GGUF(F, f) LATENT_GGUF_PASS(F, f, true, "expand") LATENT_GGUF_PASS(F, f, false, "contract")
// The expert formats of the GSQ-RCO releases (ops::latentGgufFormat).
LATENT_GGUF(FmtIQ1M, "iq1m")
LATENT_GGUF(FmtIQ2XXS, "iq2xxs")
LATENT_GGUF(FmtIQ2XS, "iq2xs")
LATENT_GGUF(FmtIQ2S, "iq2s")
LATENT_GGUF(FmtIQ3XXS, "iq3xxs")
LATENT_GGUF(FmtIQ3S, "iq3s")
