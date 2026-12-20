"""The head's side of a layer split: a link to the first stage, which passes
each message around the ring and back, and the calls the runtime makes on it
(one pass's rows out and back, sequences, checkpoints).

One connection, one message in flight: the ring answers in order, so a
reader thread takes each reply for the message that waits for it.

Standard library only.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass, field

from . import stage_wire as wire

# A handshake or control message's wait, and a pass's: a prefill chunk's
# layers take seconds, a stalled stage is noticed by the ring's own timeout.
CONTROL_SECONDS = 60.0
PASS_SECONDS = 600.0


class LinkError(Exception):
    """A split that cannot be made: a stage that does not answer, refuses, or
    runs different files."""


@dataclass
class StageInfo:
    """A stage as the head learned it from the handshake."""

    addr: str
    name: str = ""
    lo: int = 0
    hi: int = 0
    rows: int = 0
    mem: float = 0.0
    gbs: float = 0.0
    fixed: bool = False


@dataclass
class _Reply:
    """What the reader fills for one message in flight."""

    header: wire.Header | None = None
    payload: bytes = b""
    rows: memoryview | None = None
    done: threading.Event = field(default_factory=threading.Event)


class Link:
    """The head's connection to its stages, through the first one."""

    def __init__(
        self,
        stages,
        model_dir,
        *,
        row_bytes,
        identity="",
        timeout=CONTROL_SECONDS,
        connect_timeout=10.0,
    ):
        self._stages = list(stages)
        self.model_dir = model_dir
        self.row_bytes = tuple(row_bytes)
        self.identity = identity
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.first = 0
        self.stages_info = []
        self.rtt_ms = 0.0
        self._conn = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._pending = None
        self._why = ""
        self._closed = False
        self._reader = None

    # -- the handshake ----------------------------------------------------

    def connect(self) -> None:
        """Connects to the first stage and hands the ring its layers.

        Raises LinkError, with the reason, when a stage does not answer or
        refuses, or runs other model files.
        """
        if not self._stages:
            raise LinkError("no stage to connect to")
        addr = self._stages[0]
        host, _, port = addr.partition(":")
        try:
            conn = socket.create_connection(
                (host, int(port or 9330)), timeout=self.connect_timeout
            )
        except (OSError, ValueError) as error:
            raise LinkError(f"cannot reach the stage at {addr}: {error}") from None
        conn.settimeout(self.timeout)
        self._conn = conn
        self._reader = threading.Thread(
            target=self._read_loop, name="splash-link", daemon=True
        )
        self._reader.start()
        started = time.monotonic()
        body = json.dumps(
            {
                "proto": wire.WIRE_PROTO,
                "digest": self.identity,
                "row_bytes": list(self.row_bytes),
                "chain": self._stages[1:],
                "query": False,
            }
        ).encode()
        header, payload = self._round_trip(wire.HELLO, payload=body)
        if header.failed:
            error = _error_of(payload) or "the stage refused the split"
            raise LinkError(error)
        answer = _json(payload)
        if not isinstance(answer, dict):
            raise LinkError(f"the stage at {addr} answered nothing usable")
        error = answer.get("error")
        if error:
            raise LinkError(str(error))
        found = answer.get("stages") or []
        for item in found:
            if not isinstance(item, dict):
                continue
            self.stages_info.append(
                StageInfo(
                    addr=addr,
                    name=str(item.get("name") or ""),
                    lo=int(item.get("lo") or 0),
                    hi=int(item.get("hi") or 0),
                    rows=int(item.get("rows") or 0),
                )
            )
        self.first = answer.get("first")
        if self.first is None and self.stages_info:
            self.first = self.stages_info[0].lo
        if not isinstance(self.first, int) or self.first <= 0:
            raise LinkError(f"the stage at {addr} holds no layers after the head's")
        self.rtt_ms = (time.monotonic() - started) * 1000

    def rows(self) -> int:
        """The most rows one pass may carry: the stages' least."""
        counts = [s.rows for s in self.stages_info if s.rows > 0]
        return min(counts) if counts else 0

    # -- the runtime's calls ----------------------------------------------

    def pass_(
        self,
        kind,
        *,
        seq,
        pos,
        rows,
        n_pend=0,
        snap=-1,
        snap_row=0,
        x,
        y,
        inj,
    ):
        """One pass: its rows' state to the stages, theirs back in place.
        False once the stages are lost (the rows are then garbage)."""
        reply = _Reply(rows=x)
        payload = [bytes(x), bytes(y), bytes(inj)]
        header = self._send(
            wire.encode(
                kind,
                seq=seq,
                pos=pos,
                rows=rows,
                n_pend=n_pend,
                a=snap,
                b=snap_row,
                payload=b"".join(payload),
            ),
            reply,
            PASS_SECONDS,
        )
        if header is None:
            return False
        # A prefill comes back as its residual streams alone, its last
        # block's injection already applied; a step and a verify as all three.
        xb = rows * self.row_bytes[0]
        yb = rows * self.row_bytes[1]
        ib = rows * self.row_bytes[2]
        expected = xb if kind == wire.PREFILL else xb + yb + ib
        data = reply.payload
        if len(data) != expected:
            self._lose(f"the stage sent {len(data)} bytes back, not {expected}")
            return False
        x[:] = data[:xb]
        if kind != wire.PREFILL:
            y[:] = data[xb : xb + yb]
            inj[:] = data[xb + yb :]
        return True

    def new_seq(self, limit):
        header, payload = self._call(wire.NEW_SEQ, a=limit)
        return header.seq if header is not None else -1

    def grow(self, seq, need):
        header, _ = self._call(wire.GROW, seq=seq, a=need)
        if header is None:
            return -1
        if header.failed:
            return -1
        return header.b

    def drop_kv(self, seq):
        self._call(wire.DROP_KV, seq=seq)

    def reset(self, seq):
        self._call(wire.RESET, seq=seq)

    def new_checkpoint(self):
        header, _ = self._call(wire.NEW_CKPT)
        return header.a if header is not None else -1

    def save(self, seq, ckpt, pos):
        self._call(wire.SAVE, seq=seq, pos=pos, a=ckpt)

    def restore(self, seq, ckpt):
        self._call(wire.RESTORE, seq=seq, a=ckpt)

    def flush(self, seq, n_pend):
        self._call(wire.FLUSH, seq=seq, n_pend=n_pend)

    def rope(self, seq, rope_n, rope_delta, table):
        self._call(wire.ROPE, seq=seq, a=rope_n, b=rope_delta, payload=table or b"")

    def lost(self) -> str:
        """Why the stages no longer answer, or "" while they do."""
        return self._why

    def close(self) -> None:
        """Ends the link; idempotent."""
        self._closed = True
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        reply = self._pending
        if reply is not None:
            reply.done.set()

    # -- the message in flight --------------------------------------------

    def _call(self, op, *, seq=-1, pos=0, n_pend=0, a=0, b=0, payload=b""):
        """One control message, waited for; (None, b"") once lost."""
        header = self._send(
            wire.encode(op, seq=seq, pos=pos, n_pend=n_pend, a=a, b=b, payload=payload),
            reply := _Reply(),
            self.timeout,
        )
        return (header, reply.payload) if header is not None else (None, b"")

    def _round_trip(self, op, *, payload=b""):
        header = self._send(
            wire.encode(op, payload=payload), reply := _Reply(), self.timeout
        )
        if header is None:
            raise LinkError(self._why or "the stage did not answer")
        return header, reply.payload

    def _send(self, message, reply, seconds):
        with self._lock:
            if self._why:
                return None
            if self._closed or self._conn is None:
                return None
            number = self._next_id
            self._next_id += 1
            # The id is the header's, written over the zero encode() put there.
            message = bytearray(message)
            message[8:12] = number.to_bytes(4, "little")
            self._pending = reply
            failure = None
            try:
                self._conn.sendall(bytes(message))
            except OSError as error:
                failure = f"the stage stopped answering ({error})"
        if failure is not None:
            self._lose(failure)
            self._pending = None
            reply.done.set()
            return None
        if not reply.done.wait(seconds):
            self._lose("the stage did not answer in time")
            return None
        header = reply.header
        self._pending = None
        if header is None:
            return None
        return header

    def _read_loop(self):
        conn = self._conn
        while True:
            try:
                message = wire.read_message(conn)
            except (OSError, ValueError) as error:
                self._lose(f"the stage stopped answering ({error})")
                return
            if message is None:
                self._lose("the stage closed the connection")
                return
            header, payload = message
            reply = self._pending
            if reply is None:
                self._lose("the stage answered nothing that was asked")
                return
            reply.header = header
            reply.payload = payload
            reply.done.set()

    def _lose(self, why) -> None:
        with self._lock:
            if not self._why:
                self._why = why
            reply = self._pending
        if reply is not None:
            reply.done.set()


def _json(payload):
    try:
        return json.loads(payload.decode("utf-8", "replace"))
    except ValueError:
        return None


def _error_of(payload) -> str:
    answer = _json(payload)
    if isinstance(answer, dict):
        return str(answer.get("error") or "")
    return ""


def read_stage(addr, model_dir, identity="", timeout=2.0):
    """What a stage at addr is: its /cluster record's name and stage_port, and
    over the wire its memory, bandwidth, rows and layers; None when it does
    not answer."""
    import http.client

    host, _, port = addr.partition(":")
    port = int(port or 9330)
    record = None
    conn = None
    try:
        conn = http.client.HTTPConnection(host, 8000, timeout=timeout)
        conn.request("GET", "/cluster")
        response = conn.getresponse()
        body = response.read(1 << 16)
        if response.status == 200:
            record = _json(body)
    except (OSError, ValueError, http.client.HTTPException):
        record = None
    finally:
        if conn is not None:
            conn.close()
    info = StageInfo(addr=addr)
    if isinstance(record, dict):
        info.name = str(record.get("name") or "")
        if not record.get("stage_port"):
            return None
        port = int(record["stage_port"])
    try:
        conn = socket.create_connection((host, port), timeout=timeout)
    except (OSError, ValueError):
        return None
    try:
        conn.settimeout(timeout)
        body = json.dumps(
            {"proto": wire.WIRE_PROTO, "digest": identity, "query": True}
        ).encode()
        if not wire.write_all(conn, wire.encode(wire.HELLO, id=1, payload=body)):
            return None
        message = wire.read_message(conn)
        if message is None:
            return None
        header, payload = message
        answer = _json(payload)
        if header.failed or not isinstance(answer, dict):
            return None
        info.name = str(answer.get("name") or info.name)
        info.mem = float(answer.get("mem") or 0.0)
        info.gbs = float(answer.get("gbs") or 0.0)
        info.rows = int(answer.get("rows") or 0)
        info.lo = int(answer.get("lo") or 0)
        info.hi = int(answer.get("hi") or 0)
        info.fixed = bool(answer.get("fixed"))
        return info
    except (OSError, ValueError):
        return None
    finally:
        conn.close()
