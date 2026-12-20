"""A stage of a layer split: holds a run of a Qwen4 model's layers for a head
another Mac runs, passes each head message to the model and answers it, one
head at a time.

The runtime's stage model answers the passes and the sequence calls (the
`StageModel` protocol below); this module is the wire's server side.

Standard library only.
"""

from __future__ import annotations

import json
import socket
import threading
from dataclasses import dataclass
from typing import Protocol

from . import stage_wire as wire


class StageError(Exception):
    """A stage that cannot do what the head asked (its reason goes back)."""


class HeadLeft(Exception):
    """The head's connection ended."""


@dataclass
class StageInfo:
    """What a stage is, as its handshake answers."""

    name: str
    lo: int
    hi: int
    rows: int
    mem: float = 0.0
    gbs: float = 0.0
    fixed: bool = False


class StageModel(Protocol):
    """What a stage's runtime model does with a head's messages."""

    def new_seq(self, limit: int) -> int: ...

    def grow(self, seq: int, need: int) -> int: ...

    def drop_kv(self, seq: int) -> None: ...

    def reset(self, seq: int) -> None: ...

    def new_checkpoint(self) -> int: ...

    def save(self, seq: int, ckpt: int, pos: int) -> None: ...

    def restore(self, seq: int, ckpt: int) -> None: ...

    def flush(self, seq: int, n_pend: int) -> None: ...

    def rope(self, seq: int, rope_n: int, rope_delta: int, table: bytes) -> None: ...

    def run_pass(self, header: wire.Header, payload: bytes) -> bytes:
        """Runs a pass's rows through this stage's layers: the state after
        them (a prefill's residual streams alone)."""
        ...


class HeadSession:
    """One head's messages on one connection, from its handshake to its end."""

    def __init__(
        self, conn, model, layers, *, identity="", hello_timeout=60.0, on_head=None
    ):
        self.conn = conn
        self.model = model
        self.layers = layers
        self.identity = identity
        self.hello_timeout = hello_timeout
        # Called with the head's record ({id, name, port}) as its hello arrives.
        self.on_head = on_head
        # The run this stage keeps whatever the head assigns (--split-layers),
        # which a query answers, as (lo, hi); none without one.
        self.info_layers = None
        self.held = (0, 0)

    def run(self) -> None:
        """Serves the head until it leaves; HeadLeft ends it."""
        header, payload = self._read(self.hello_timeout)
        if header.op != wire.HELLO:
            raise HeadLeft("the head did not say hello")
        hello = _json(payload)
        if not isinstance(hello, dict):
            raise HeadLeft("the head's hello is not JSON")
        if self.on_head is not None:
            self.on_head({key: hello.get(key) for key in ("id", "name", "port")})
        info = self.info
        if hello.get("query"):
            # Before any assignment, the run --split-layers keeps answers (a
            # head asks where its layers end).
            if not info.lo and not info.hi and self.info_layers:
                info.lo, info.hi = self.info_layers
            answer = {
                "name": info.name,
                "mem": info.mem,
                "gbs": info.gbs,
                "rows": info.rows,
                "lo": info.lo,
                "hi": info.hi,
                "fixed": bool(info.fixed),
            }
            error = self._refusal(hello)
            if error:
                answer["error"] = error
            self._answer(header, answer, failed=bool(error))
            return
        error = self._refusal(hello)
        if error:
            self._answer(header, {"error": error}, failed=True)
            return
        assign = [
            tuple(item)
            for item in hello.get("assign") or []
            if isinstance(item, list) and len(item) == 2
        ]
        try:
            self.held = self.layers(assign)
        except StageError as error:
            self._answer(header, {"error": str(error)}, failed=True)
            return
        info = self.info
        info.lo, info.hi = self.held
        self._answer(
            header,
            {
                "stages": [
                    {"name": info.name, "lo": info.lo, "hi": info.hi, "rows": info.rows}
                ],
                "first": info.lo,
            },
        )
        while True:
            header, payload = self._read(None)
            if wire.is_pass(header.op):
                answer = self.model.run_pass(header, payload)
                if not wire.write_all(
                    self.conn,
                    wire.encode(
                        header.op, id=header.id, rows=header.rows, payload=answer
                    ),
                ):
                    raise HeadLeft("the head left")
                continue
            if header.op == wire.NEW_SEQ:
                header = header._replace(seq=self.model.new_seq(header.a))
            elif header.op == wire.GROW:
                held = self.model.grow(header.seq, header.a)
                if held < 0:
                    header = header._replace(flags=header.flags | wire.FAIL)
                else:
                    header = header._replace(b=held)
            elif header.op == wire.DROP_KV:
                self.model.drop_kv(header.seq)
            elif header.op == wire.RESET:
                self.model.reset(header.seq)
            elif header.op == wire.NEW_CKPT:
                header = header._replace(a=self.model.new_checkpoint())
            elif header.op == wire.SAVE:
                self.model.save(header.seq, header.a, header.pos)
            elif header.op == wire.RESTORE:
                self.model.restore(header.seq, header.a)
            elif header.op == wire.FLUSH:
                self.model.flush(header.seq, header.n_pend)
            elif header.op == wire.ROPE:
                self.model.rope(header.seq, header.a, header.b, payload)
            if not wire.write_all(
                self.conn,
                wire.encode(
                    header.op,
                    flags=header.flags,
                    id=header.id,
                    seq=header.seq,
                    a=header.a,
                    b=header.b,
                ),
            ):
                raise HeadLeft("the head left")

    @property
    def info(self) -> StageInfo:
        return self._info

    def attach(self, info: StageInfo) -> None:
        self._info = info

    def _refusal(self, hello) -> str:
        if hello.get("proto") != wire.WIRE_PROTO:
            return "another version of Splash (update both Macs)"
        digest = hello.get("digest")
        if digest and self.identity and digest != self.identity:
            return (
                "its model files differ from the head's (the same model on both Macs)"
            )
        return ""

    def _read(self, timeout):
        try:
            message = wire.read_message(self.conn, timeout)
        except (OSError, ValueError) as error:
            raise HeadLeft(str(error)) from None
        if message is None:
            raise HeadLeft("the head left")
        return message

    def _answer(self, header, body, failed=False):
        flags = header.flags | (wire.FAIL if failed else 0)
        payload = json.dumps(body).encode()
        if not wire.write_all(
            self.conn,
            wire.encode(header.op, flags=flags, id=header.id, payload=payload),
        ):
            raise HeadLeft("the head left")


class StageServer:
    """A stage's listener: one head at a time, each served until it leaves."""

    def __init__(
        self,
        host,
        port,
        info,
        layers,
        *,
        identity="",
        hello_timeout=60.0,
        on_status=None,
    ):
        self.host = host
        self.port = port
        self.model = None
        self._info = info
        self._layers = layers
        self._identity = identity
        self._hello_timeout = hello_timeout
        self._on_status = on_status
        self._listener = None
        self._conn = None
        self._stop = threading.Event()
        # The run this stage keeps whatever the head assigns (--split-layers),
        # which its sessions' queries answer, as (lo, hi); none without one.
        self.info_layers = None
        self.bound_port = 0
        self._error = ""

    @property
    def error(self) -> str:
        return self._error

    def local_address(self) -> str:
        """This Mac's address of the connection being served, as the head
        reached it (the listener's port on its network); "" with none."""
        conn = self._conn
        if conn is None:
            return ""
        try:
            return str(conn.getsockname()[0])
        except OSError:
            return ""

    def _on_head(self, head) -> None:
        # The head this stage serves, which its record reports (stage_of).
        self.head = head

    def _say(self, text) -> None:
        if self._on_status is not None:
            self._on_status(text)

    def serve_forever(self) -> None:
        """Listens once and serves heads until stop()."""
        try:
            self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._listener.bind((self.host, self.port))
            self._listener.listen(1)
            self.bound_port = self._listener.getsockname()[1]
            self._say(
                f"listening on port {self.bound_port}; a head that connects says which layers to load"
            )
        except OSError as error:
            self._error = f"cannot listen on {self.host}:{self.port}: {error}"
            self._stop.set()
            return
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = self._listener.accept()
                except OSError:
                    break
                if self._stop.is_set():
                    # The connection stop() made to wake this accept.
                    conn.close()
                    break
                self._conn = conn
                session = HeadSession(
                    conn,
                    self.model,
                    self._layers,
                    identity=self._identity,
                    hello_timeout=self._hello_timeout,
                    on_head=self._on_head,
                )
                session.attach(self._info)
                session.info_layers = self.info_layers
                try:
                    session.run()
                except HeadLeft:
                    pass
                finally:
                    self._conn = None
                    try:
                        conn.close()
                    except OSError:
                        pass
                self._say("the head left; waiting for the next one")
        finally:
            # The engine holds the port by now when release_port gave it up;
            # a listener still ours closes here.
            listener, self._listener = self._listener, None
            if listener is not None:
                try:
                    listener.close()
                except OSError:
                    pass

    def release_port(self) -> None:
        """Gives the port up for the engine that serves the head, from inside
        the head's session (before its assignment is answered): the listener
        closes, the session's connection stays, and serve_forever ends once
        the session does."""
        self._stop.set()
        listener, self._listener = self._listener, None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass

    def stop(self) -> None:
        """Stops listening and ends the head's session; idempotent."""
        self._stop.set()
        listener, self._listener = self._listener, None
        if listener is not None:
            # A blocked accept() is woken by a connection, not by shutdown or
            # close on another thread (macOS): connect to it once.
            try:
                address = listener.getsockname()
                with socket.create_connection(address, timeout=1.0):
                    pass
            except OSError:
                pass
            try:
                listener.close()
            except OSError:
                pass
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


def _json(payload):
    try:
        return json.loads(payload.decode("utf-8", "replace"))
    except ValueError:
        return None
