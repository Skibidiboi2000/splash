"""Where a split's layers go: each Mac's run of layers, so that a token's pass
is fastest (each Mac's layers over its memory bandwidth, one Mac after
another) while every Mac holds its run in memory.

A dynamic program over (Mac, layers placed), as kapitsa's place.cpp: a Mac's
run is a span of layers, and equal passes leave the spanning whose Macs keep
the most free memory.

Standard library only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Member:
    """One Mac of a split: what it may hold, and how fast it reads."""

    name: str
    mem: float
    gbs: float = 0.0


@dataclass
class LayerCost:
    """One layer: the bytes a Mac holds for it, and reads for a token."""

    weights: float
    decode: float


@dataclass
class Placement:
    """A split's layers over its Macs: member i holds [lo[i], lo[i + 1])."""

    fits: bool = False
    ms: float = 0.0
    lo: list[int] = field(default_factory=list)
    held: list[float] = field(default_factory=list)


def place(layers, head, min_head, members):
    """The fastest placement of `layers` over `members`.

    head: what the first member holds and reads besides its layers (the
    embedding, the head); min_head: the fewest layers it keeps (the PLE
    block reads the tokens). Fits only when every member holds at least one
    layer in its memory.
    """
    count = len(layers)
    macs = len(members)
    out = Placement()
    if macs < 1 or count < macs or min_head > count - (macs - 1):
        return out
    # A Mac of unknown bandwidth counts as the slowest known one: any common
    # value orders the runs the same way.
    known = [m.gbs for m in members if m.gbs > 0]
    slowest = min(known) if known else 100.0
    weight_sum = [0.0] * (count + 1)
    decode_sum = [0.0] * (count + 1)
    for i, layer in enumerate(layers):
        weight_sum[i + 1] = weight_sum[i] + layer.weights
        decode_sum[i + 1] = decode_sum[i] + layer.decode
    no = math.inf
    best = [[no] * (count + 1) for _ in range(macs + 1)]
    slack = [[no] * (count + 1) for _ in range(macs + 1)]
    start = [[-1] * (count + 1) for _ in range(macs + 1)]
    best[0][0] = 0.0
    for i in range(macs):
        member = members[i]
        gbs = member.gbs if member.gbs > 0 else slowest
        own_w = head.weights if i == 0 else 0.0
        own_r = head.decode if i == 0 else 0.0
        for a in range(count):
            before = best[i][a]
            if before == no:
                continue
            least = max(1, min_head if i == 0 else 1)
            for b in range(a + least, count - (macs - 1 - i) + 1):
                held = own_w + weight_sum[b] - weight_sum[a]
                if held > member.mem:
                    break  # more layers only need more
                # Seconds (a GB/s is 1e9 bytes a second, in bytes here).
                seconds = before + (own_r + decode_sum[b] - decode_sum[a]) / (gbs * 1e9)
                free = min(slack[i][a], member.mem - held)
                current = best[i + 1][b]
                tolerance = 1e-9 * max(seconds, 0.0 if current == no else current)
                if seconds < current - tolerance or (
                    current != no
                    and abs(seconds - current) <= tolerance
                    and free > slack[i + 1][b]
                ):
                    best[i + 1][b] = seconds
                    slack[i + 1][b] = free
                    start[i + 1][b] = a
    if best[macs][count] == no:
        return out
    out.fits = True
    out.ms = best[macs][count] * 1000.0
    out.lo = [count] * (macs + 1)
    k = count
    for i in range(macs, 0, -1):
        k = start[i][k]
        out.lo[i - 1] = k
    for i in range(macs):
        run_w = weight_sum[out.lo[i + 1]] - weight_sum[out.lo[i]]
        out.held.append((head.weights if i == 0 else 0.0) + run_w)
    return out
