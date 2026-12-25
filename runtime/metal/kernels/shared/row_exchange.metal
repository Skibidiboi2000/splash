// A row exchange with the GPU of another Mac (metal/abi/RowExchange.h,
// ops/RowExchange.hpp) inside a running command: what this GPU stores reaches
// this Mac's host, and what that host stores reaches this GPU, only through a
// memory scope Metal's public headers leave out (kernels/host_step.metal).
#pragma METAL internals : enable
#include "metal/abi/RowExchange.h"

using namespace metal;

constexpr constant thread_scope kSystemScope = static_cast<thread_scope>(3);

inline void system_fence() { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope); }

// Tells the host that its command runs.
kernel void row_exchange_begin(volatile coherent(system) device uint *words [[buffer(0)]],
                               constant RowExchangeParams &p [[buffer(1)]]) {
  words[SPLASH_EXCHANGE_BEGUN] = p.stamp;
  system_fence();
}

// One thread a line. The check follows the values it covers.
kernel void row_exchange_send(device const bfloat *rows [[buffer(0)]],
                              volatile coherent(system) device uint *lines [[buffer(1)]],
                              constant RowExchangeParams &p [[buffer(2)]], uint line [[thread_position_in_grid]]) {
  const uint first = line * SPLASH_EXCHANGE_LINE_VALUES;
  if (first >= p.values) return;
  volatile coherent(system) device uint *out = lines + line * SPLASH_EXCHANGE_LINE_WORDS;
  uint check = splash_exchange_seed(p.stamp);
  for (uint word = 0; word < SPLASH_EXCHANGE_LINE_WORDS - 1; ++word) {
    const uint at = first + 2 * word;
    const bfloat2 pair(at < p.values ? rows[at] : bfloat(0), at + 1 < p.values ? rows[at + 1] : bfloat(0));
    const uint bits = as_type<uint>(pair);
    check ^= splash_exchange_part(bits, word);
    out[word] = bits;
  }
  system_fence();
  out[SPLASH_EXCHANGE_LINE_WORDS - 1] = check;
  system_fence();
}

// One thread waits until the host brought the exchange in, at most p.loads
// loads, whose end counts as a fault. Behind a fault it hardly waits: a host
// that is gone would else hold the GPU a bound an exchange.
kernel void row_exchange_wait(volatile coherent(system) device const uint *words [[buffer(0)]],
                              device atomic_uint *faults [[buffer(1)]], constant RowExchangeParams &p [[buffer(2)]]) {
  const uint loads = atomic_load_explicit(faults + SPLASH_EXCHANGE_FAULTS, memory_order_relaxed) ? 1024 : p.loads;
  for (uint n = 0; n < loads; ++n) {
    system_fence();
    if (as_type<int>(words[SPLASH_EXCHANGE_ARRIVED] - p.stamp) >= 0) return;
  }
  atomic_fetch_add_explicit(faults + SPLASH_EXCHANGE_FAULTS, 1, memory_order_relaxed);
}

// The values of `line` into `out`, or false for a broken line, looked at again
// for a while: the host's stores may reach the GPU after the word that says so.
inline bool exchange_line(volatile coherent(system) device const uint *lines, uint line, uint stamp,
                          thread bfloat *out) {
  volatile coherent(system) device const uint *in = lines + line * SPLASH_EXCHANGE_LINE_WORDS;
  for (uint attempt = 0; attempt < 4096; ++attempt) {
    if (attempt) system_fence();
    uint check = splash_exchange_seed(stamp);
    for (uint word = 0; word < SPLASH_EXCHANGE_LINE_WORDS - 1; ++word) {
      const uint bits = in[word];
      check ^= splash_exchange_part(bits, word);
      const bfloat2 pair = as_type<bfloat2>(bits);
      out[2 * word] = pair.x;
      out[2 * word + 1] = pair.y;
    }
    if (in[SPLASH_EXCHANGE_LINE_WORDS - 1] == check) return true;
  }
  return false;
}

// One thread a line: the rows the other Mac sent, and with ADD their sum with
// this Mac's, each value rounded once. A broken line leaves NaN, which no
// decode step keeps.
template <bool ADD>
kernel void row_exchange_receive(volatile coherent(system) device const uint *lines [[buffer(0)]],
                                 device bfloat *rows [[buffer(1)]], device atomic_uint *faults [[buffer(2)]],
                                 constant RowExchangeParams &p [[buffer(3)]],
                                 uint line [[thread_position_in_grid]]) {
  const uint first = line * SPLASH_EXCHANGE_LINE_VALUES;
  if (first >= p.values) return;
  bfloat values[SPLASH_EXCHANGE_LINE_VALUES];
  const bool whole = exchange_line(lines, line, p.stamp, values);
  if (!whole) atomic_fetch_add_explicit(faults + SPLASH_EXCHANGE_FAULTS, 1, memory_order_relaxed);
  const uint count = min(SPLASH_EXCHANGE_LINE_VALUES, p.values - first);
  for (uint value = 0; value < count; ++value)
    rows[first + value] = !whole ? as_type<bfloat>(ushort(0x7fc0)) : ADD ? bfloat(float(rows[first + value]) + float(values[value]))
                                                     : values[value];
}
template [[host_name("row_exchange_receive")]] kernel void row_exchange_receive<false>(
    volatile coherent(system) device const uint *, device bfloat *, device atomic_uint *, constant RowExchangeParams &, uint);
template [[host_name("row_exchange_add")]] kernel void row_exchange_receive<true>(
    volatile coherent(system) device const uint *, device bfloat *, device atomic_uint *, constant RowExchangeParams &, uint);
