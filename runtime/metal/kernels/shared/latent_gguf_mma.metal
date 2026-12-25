#include "metal/abi/LatentExperts.h"

// NemoChonk's routed experts in the GGUF grid formats on Apple7/8 (M1/M2), for
// the rows latent_gguf.metal gives its matrix tile: its bindings, grids and
// outputs, on the simdgroup MMA tile (kernels/common/gguf_mma_tile.h), whose
// sums keep one order whatever the tile's rows.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/latent_activation.h"
#include "metal/kernels/common/moe_expert_slab.h"

using namespace gguf_mma;

namespace gguf_mma {
// A lane's two rows of each fragment, which lie where the tile's routes say.
template <uint FM> struct RoutedRows {
  device const uint2 *rows[FM][2];
};
template <uint FM>
inline void load_inputs(RoutedRows<FM> x, uint, uint k0, sgmatrix::Lane, thread uint2 (&v)[FM][2]) {
#pragma unroll
  for (uint r = 0; r < FM; ++r)
#pragma unroll
    for (uint e = 0; e < 2; ++e) v[r][e] = x.rows[r][e][k0 / 4];
}
} // namespace gguf_mma

// Tiles of up to 32 routes of one expert (latent_group), grid (outputs / 64,
// tiles), 64 threads: a simdgroup 32 columns. A tile runs the fewest 8-row
// fragments that hold its routes; the rows past them read the last one's.
template <class F, bool Up>
kernel void latent_gguf_mma(device const bfloat *x [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                            device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                            device const uint *grouped_routes [[buffer(4)]],
                            device const uint4 *tile_descs [[buffer(5)]], device bfloat *y [[buffer(6)]],
                            uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Inputs = Up ? LATENT_WIDTH : LATENT_HIDDEN, Outputs = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  threadgroup half stage[2 * kSimdgroupStage];
  threadgroup half2 tl[kQuantPairTableEntries];
  if (g.y >= tile_descs[0].y) return;
  const uint4 desc = tile_descs[2 + g.y];   // expert, first grouped route, routes
  device const uint *routes = grouped_routes + desc.y;
  const MoeGgufSegment s =
      moe_gguf_planes(kQuantFormats[F::Id], F::Id, w0, w1, meta, ulong(desc.x) * Outputs, Inputs / 32u);
  const uint origin = g.x * 2u * kColumns + sg * kColumns;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  mma_pair_table<F>(tl, sg * 32u + lane, 64u);
  const auto run = [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    RoutedRows<FM> rows;
    const uint column = 4u * (l.fm >> 1) + 16u * (l.fm & 1);
#pragma unroll
    for (uint r = 0; r < FM; ++r)
#pragma unroll
      for (uint e = 0; e < 2; ++e) {
        const uint route = routes[min(8u * r + l.fn + e, desc.z - 1u)];
        rows.rows[r][e] = reinterpret_cast<device const uint2 *>(
            x + (ulong(Up ? route / LATENT_ROUTES : route) * Inputs + column));
      }
    float2 acc[FN][FM];
    zero(acc);
    accumulate<F, FM, FM == 1>(rows, s.w0, s.w1, s.meta, Inputs, origin, stage + sg * kSimdgroupStage, tl, lane, 0u,
                               Inputs / kStep, acc);
    elements(acc, l, [&](uint row, uint c, float v) {
      if (row >= desc.z) return;
      y[ulong(routes[row]) * Outputs + origin + c] = Up ? bfloat(clamped_square(float(bfloat(v)))) : bfloat(v);
    });
  };
  if (desc.z <= 8) run(integral_constant<uint, 1>{});
  else if (desc.z <= 16) run(integral_constant<uint, 2>{});
  else if (desc.z <= 24) run(integral_constant<uint, 3>{});
  else run(integral_constant<uint, 4>{});
}

#define LATENT_GGUF_MMA(F, f)                                                                              \
  template [[host_name("latent_gguf_expand_mma_" f)]] kernel decltype(latent_gguf_mma<F, true>)            \
      latent_gguf_mma<F, true>;                                                                            \
  template [[host_name("latent_gguf_contract_mma_" f)]] kernel decltype(latent_gguf_mma<F, false>)         \
      latent_gguf_mma<F, false>;
LATENT_GGUF_MMA(FmtIQ1M, "iq1m")
LATENT_GGUF_MMA(FmtIQ2XXS, "iq2xxs")
LATENT_GGUF_MMA(FmtIQ2XS, "iq2xs")
LATENT_GGUF_MMA(FmtIQ2S, "iq2s")
LATENT_GGUF_MMA(FmtIQ3XXS, "iq3xxs")
LATENT_GGUF_MMA(FmtIQ3S, "iq3s")
