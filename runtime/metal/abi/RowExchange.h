#pragma once

// Rows of bf16 values two Macs' GPUs pass each other inside their commands,
// through buffers the hosts of both carry between them (ops/RowExchange.hpp,
// model/ShareLink.hpp): lines of 16 words, 15 of them two values each, in row
// order, and a check of the line over them and the stamp of its exchange. A
// reader on either side finds a line that is another exchange's, or that
// arrived in part, by its check.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define SPLASH_EXCHANGE_LINE_WORDS 16u
#define SPLASH_EXCHANGE_LINE_VALUES 30u

// The words of the buffer the host and the GPU signal each other through, each
// in a cache line of its own: the stamp of the last exchange the host brought
// in, which the GPU waits for; the stamp of the command the GPU began; and the
// lines the GPU found broken and the waits it gave up.
#define SPLASH_EXCHANGE_ARRIVED 0u
#define SPLASH_EXCHANGE_BEGUN 64u
#define SPLASH_EXCHANGE_FAULTS 128u
#define SPLASH_EXCHANGE_WORDS 192u

struct RowExchangeParams {
  uint32_t values; // of every row
  uint32_t stamp;
  uint32_t loads;  // the most a wait makes
};

// A line's check: the seed of its stamp, then, exclusive or, each word's part: the
// word times an odd factor of its place, turned by a number of bits of its place.
// Words of another exchange may differ from this one's alike, in a sign alone
// too, whose bit no factor moves: turned apart, two of them do not cancel.
static inline uint32_t splash_exchange_seed(uint32_t stamp) { return stamp * 0x9e3779b1u ^ 0x5bd1e995u; }
static inline uint32_t splash_exchange_part(uint32_t word, uint32_t at) {
  const uint32_t mixed = word * (0x9e3779b1u * (2u * at + 3u)), turn = 2u * at + 1u;
  return mixed << turn | mixed >> (32u - turn);
}
