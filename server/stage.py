"""The servers' part of a model split across two Macs by its layers.

The head's server asks the stage's for the layers it keeps and assigns them
(assign); the stage's answers until a head has (Listener), and its engine then
takes the port. The engines speak the wire's other messages, and answer the same
hello, themselves (runtime/model/SplitWire.hpp).

Standard library only.
"""

from __future__ import annotations

import json
import socket
import struct
import time

# A message's 64-byte header: magic, op, flags, id, seq, pos, rows, back, a, b,
# reserved, the bytes that follow it, and four words. A hello's follow as JSON.
HEADER = struct.Struct("<IHHI4i2iIQ4I")
MAGIC = 0x5049504B
PROTO = 8
HELLO = 1
FAILED = 1
MOST_BYTES = 65536

# The port a stage listens on for its head unless --stage-port names another.
PORT = 9330
# How long a head waits for a stage that does not listen yet, and for the answer
# of one whose engine is still starting (it may calibrate its Neural Engine).
CONNECT_SECONDS = 60.0
ANSWER_SECONDS = 900.0
# How long a connected head may take to say its hello.
HELLO_SECONDS = 10.0


class StageError(Exception):
    """A split that cannot be made, in the words a user reads."""


def _send(sock, body, *, number=0, failed=False):
    payload = json.dumps(body).encode()
    header = HEADER.pack(
        *(MAGIC, HELLO, FAILED if failed else 0, number, -1),
        *(0, 0, 0, 0, 0, 0, len(payload), 0, 0, 0, 0),
    )
    sock.sendall(header + payload)


def _exactly(sock, count, deadline):
    data = b""
    while len(data) < count:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the message did not end in time")
        sock.settimeout(left)
        piece = sock.recv(count - len(data))
        if not piece:
            raise ConnectionError("the connection ended")
        data += piece
    return data


def _receive(sock, seconds):
    """A hello or its answer, whole within `seconds`: its id, whether it failed,
    and its JSON object. ValueError for anything else."""
    deadline = time.monotonic() + seconds
    magic, op, flags, number, *_, size, _, _, _, _ = HEADER.unpack(
        _exactly(sock, HEADER.size, deadline)
    )
    if magic != MAGIC or op != HELLO or size > MOST_BYTES:
        raise ValueError("not a split's hello")
    try:
        body = json.loads(_exactly(sock, size, deadline))
    except RecursionError:
        body = None
    if not isinstance(body, dict):
        raise ValueError("a hello that is no JSON object")
    return number, bool(flags & FAILED), body


def _run(value):
    """The layers [first, end) `value` names after the head's, or None."""
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(type(layer) is int for layer in value)
        and 0 < value[0] < value[1]
    ):
        return tuple(value)
    return None


def _words(run):
    return f"{run[0]}-{run[1] - 1}"


class Listener:
    """A stage's port before its engine has it."""

    def __init__(self, host, port, kept=None):
        """Listens on `host`:`port` for a head. `kept` is the run of layers
        [first, end) this Mac holds whatever a head assigns, or None."""
        self._kept = kept
        self._listener = socket.create_server(
            (host, port),
            family=socket.AF_INET6 if ":" in host else socket.AF_INET,
            backlog=8,
        )
        self.port = self._listener.getsockname()[1]
        # The id of the head's server, once it assigned this Mac its layers.
        self.head = ""

    def assigned(self):
        """Answers heads until one assigns this Mac its layers. Returns them,
        [first, end), and this Mac's address as that head reached it, with the
        port free for the engine."""
        while True:
            try:
                connection, _ = self._listener.accept()
            except ConnectionAbortedError:
                # A head that left before it was answered.
                continue
            run = None
            with connection:
                address = connection.getsockname()[0]
                try:
                    number, _, hello = _receive(connection, HELLO_SECONDS)
                    refusal, run = self._answer(hello)
                    if run is not None:
                        self.head = str(hello.get("head") or "")[:64]
                        self.close()
                    # A head's engine, which names its model's files, comes
                    # back for this Mac's engine to answer.
                    if refusal:
                        _send(
                            connection, {"error": refusal}, number=number, failed=True
                        )
                    elif "model" not in hello:
                        _send(connection, {"layers": run or self._kept}, number=number)
                except (OSError, ValueError):
                    # Not a head, or one that left. An assignment stands: its
                    # head comes back to this Mac's engine.
                    pass
            if run is not None:
                return run, address

    def _answer(self, hello):
        """Why a hello is refused, or "", and the layers it assigns, if any."""
        if hello.get("proto") != PROTO:
            return "another version of Splash (update both Macs)", None
        if hello.get("query"):
            return "", None
        run = _run(hello.get("layers"))
        if run is None:
            return "the head assigned no layers after its own", None
        if self._kept not in (None, run):
            return f"it keeps layers {_words(self._kept)}, not {_words(run)}", None
        return "", run

    def close(self):
        """Gives the port up; idempotent."""
        self._listener.close()


def _ask(address, body, deadline):
    """The answer of the stage at `address` to a hello of `body`."""
    host, _, port = address.rpartition(":")
    while True:
        try:
            connection = socket.create_connection((host, int(port)), timeout=10.0)
            break
        except OSError as error:
            # The stage may start after its head, and a Thunderbolt bridge
            # that just came up has no route for a moment.
            if time.monotonic() >= deadline:
                raise StageError(
                    f"cannot reach the stage at {address}: {error}"
                ) from None
            time.sleep(0.5)
    with connection:
        try:
            _send(connection, {"proto": PROTO, **body})
            _, failed, answer = _receive(connection, ANSWER_SECONDS)
        except (OSError, ValueError) as error:
            raise StageError(
                f"the stage at {address} did not answer: {error}"
            ) from None
    if failed or "error" in answer:
        raise StageError(
            f"the stage at {address}: {answer.get('error') or 'refused the split'}"
        )
    return answer


def listens(address):
    """Whether the stage at `address` takes a connection, its engine's or, before
    that has the port, its server's."""
    host, _, port = address.rpartition(":")
    try:
        socket.create_connection((host, int(port)), timeout=5.0).close()
    except OSError:
        return False
    return True


def assign(address, layers, head=""):
    """Has the stage at `address` hold the last of a model's `layers` layers:
    those it keeps, or else the second half. Returns the first of them, where
    this Mac's end. `head` is this server's id, which the stage reports."""
    deadline = time.monotonic() + CONNECT_SECONDS
    kept = _ask(address, {"query": True}, deadline).get("layers")
    run = _run(kept or (layers - layers // 2, layers))
    if run is None or run[1] != layers:
        raise StageError(
            f"the stage at {address} keeps layers "
            f"{_words(run) if run else kept}: a stage holds the last of the "
            f"model's {layers}"
        )
    if (
        _run(_ask(address, {"layers": run, "head": head}, deadline).get("layers"))
        != run
    ):
        raise StageError(f"the stage at {address} holds other layers than assigned")
    return run[0]
