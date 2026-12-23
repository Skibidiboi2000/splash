"""The layer split's wire (docs/superpowers/plans/2026-12-20-two-mac-layer-split):
a 64-byte little-endian header and a payload, shared by the head's link and a
stage's server. A pass's payload is its rows of the residual state (x), the
block output (y) and the injection weights (inj), as the layers read and write
them.

Standard library only.
"""

from __future__ import annotations

import struct
from typing import NamedTuple

# The header's magic, "KPIP" read as a little-endian uint32.
MAGIC = 0x5049504B
# The version of the split's wire: bumped when a message's meaning changes.
# Version 7 names each page list of a sequence, whose blocks may hold window
# pages; version 6 sends the head's page lists and has the stage save and
# restore a state beside each of the head's; version 5 lets a quiet chunk carry captures, kept for the next prompt
# chunk's answer; version 4 adds quiet prompt chunks, whose answers are empty; version 3 sends
# a decode step's lanes; version 2 sends capture layer ids and row spans
# separately; version 1 carried at most two capture ids in header words and one
# row run per layer.
WIRE_PROTO = 7

# magic, op, flags, id, seq, pos, rows, n_pend, a, b, reserved, bytes, pad[4]
HEADER = struct.Struct("<IHH I iiii ii I Q 4I")

# A pass's op is its kind: a decode step, a prompt chunk, a verify of drafts.
STEP = 2
PREFILL = 3
VERIFY = 4
# What the head asks and tells a stage besides passes.
HELLO = 1
NEW_SEQ = 10
GROW = 11
DROP_KV = 12
RESET = 13
NEW_CKPT = 14
SAVE = 15
RESTORE = 16
FLUSH = 17
ROPE = 18
PING = 19
# A header's flag: the stage could not do what it was asked.
FAIL = 1


class Header(NamedTuple):
    """One message's header, as read."""

    magic: int
    op: int
    flags: int
    id: int
    seq: int
    pos: int
    rows: int
    n_pend: int
    a: int
    b: int
    reserved: int
    payload_bytes: int
    pad0: int
    pad1: int
    pad2: int
    pad3: int

    @property
    def failed(self) -> bool:
        return bool(self.flags & FAIL)


def is_pass(op: int) -> bool:
    """Whether an op is a pass, whose payload is its rows."""
    return op in (STEP, PREFILL, VERIFY)


def encode(
    op,
    *,
    flags=0,
    id=0,
    seq=-1,
    pos=0,
    rows=0,
    n_pend=0,
    a=0,
    b=0,
    payload=b"",
):
    """One message: its header and payload."""
    header = HEADER.pack(
        MAGIC,
        op,
        flags,
        id,
        seq,
        pos,
        rows,
        n_pend,
        a,
        b,
        0,
        len(payload),
        0,
        0,
        0,
        0,
    )
    return header + payload


def read_exact(sock, n, timeout=None):
    """Exactly n bytes from sock, or fewer at its end; with a timeout, each
    read waits at most that long (a socket timeout raises TimeoutError)."""
    if timeout is not None:
        sock.settimeout(timeout)
    parts = []
    left = n
    while left > 0:
        piece = sock.recv(min(left, 1 << 20))
        if not piece:
            break
        parts.append(piece)
        left -= len(piece)
    return b"".join(parts)


def read_header(sock, timeout=None):
    """One header from sock, or None at a clean end before any byte.

    Raises ValueError for a short header or another magic: a stage that
    sent part of one is broken, not done.
    """
    raw = read_exact(sock, HEADER.size, timeout)
    if not raw:
        return None
    if len(raw) != HEADER.size:
        raise ValueError(f"a short header: {len(raw)} of {HEADER.size} bytes")
    header = Header(*HEADER.unpack(raw))
    if header.magic != MAGIC:
        raise ValueError(f"not a split message (magic {header.magic:#x})")
    return header


def read_message(sock, timeout=None):
    """A header and its payload, or None at a clean end; with a timeout, the
    header's wait (the payload's reads block: it is coming once the header
    is)."""
    header = read_header(sock, timeout)
    if header is None:
        return None
    return header, read_exact(sock, header.payload_bytes)


def write_all(sock, *parts):
    """Every part sent, in order; False on an error."""
    try:
        for part in parts:
            sock.sendall(part)
    except OSError:
        return False
    return True
