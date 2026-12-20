# Two-Mac Layer Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let two Macs run one Qwen4 model together by layers, so that each holds part of it and a token's pass goes around a ring, turning two 32 GB M1 Pro nodes into one 64 GB-class server for SC117/Qwen4-35B-A3B.

**Architecture:** The native engine (C++, `runtime/`) gains a layer range `[lo, hi)` and a `Remote` hop: the head encodes its layers, sends the rows' state to the stage, the stage runs its layers and sends the state back. A new Python stage server in `server/` holds the stage's share; `install/` gains `splash stage` and `serve --split`; pairing and placement build on the existing cluster peer record.

**Tech Stack:** C++20 + Metal (runtime), Python 3.12-3.14 stdlib + the server package, the existing GGUF/`.resolved` model preparation.

**Spec:** `docs/superpowers/plans/2026-12-20-two-mac-layer-split-spec.md` (the split behavior, from nace-ai/kapitsa's `usage.md` §"Flash-Next across Macs" and `remote.h`/`pipe.h`/`stage.cpp`/`place.cpp`, applied to Splash's `runtime/` and `server/`).

## Global Constraints

- Splash requires macOS 26.4+; the engine is built with Xcode and the Metal Toolchain (`make`), tests by the repo's `.venv` Python and `make test-engine`.
- `server/` modules import each other relatively; new modules join `dev/tools/package.py`'s `SERVER_FILES` (a test keeps it complete) and `make architecture-check`'s layers.
- The native protocol between server and engine is versioned (`server/protocol.py` `PROTOCOL_VERSION`): a frame change bumps it on both sides.
- The default listener stays `127.0.0.1:8000`; a lone Mac behaves exactly as before the plan.
- The engine never waits on the network inside a GPU command buffer: a pass's hand-off is a host-side wait on a shared event, as kapitsa's `Remote` contract requires.
- a stage's rows travel as the fp32 state the layers read and write (`x`, `y`, `inj`), so a split's outputs are the same bits as a whole model's.
- Commit messages follow the repository's style (`feat(engine): ...`, `feat(cluster): ...`) and end with `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.

## Review Facts

Facts this plan's tasks rely on (checked in this checkout on 2026-12-20):

- The SC117 config's text model type is `qwen4_exp_text`, which `runtime/model/Qwen4Exp.hpp`'s `Qwen4ExpLayout` names (`modelType`), with `otherModelTypes` `{"qwen4_moe_text"}` (`runtime/model/ModelDescriptor.mm` `readsModelType` checks both).
- The runtime reads split GGUFs (`runtime/model/GgufFile.cpp`: `split.count`/`split.no`), so both shards of a 2-part GGUF are read as one target.
- The layer loop is a range: `QwenTarget::addPrefillLayers` (`runtime/model/QwenTarget.hpp`) runs `QwenPrefillLayers{first, end}` over per-family layer functions; `Qwen4ExpTarget` implements them (`runtime/model/Qwen4ExpTarget.cpp`).
- `metal::CommandGraph` orders work with events and host steps (`signal`, `wait`, `host`, `hostBeside`, `split`, `runtime/metal/CommandGraph.hpp`); the engine's `Runtime` runs prefill/decode (`runtime/model/Runtime.hpp`).
- The .79 baseline (original Splash-M1 1.8.2-m1, SC117 UD-IQ4_XS, `--max-memory 27G`): Ready in ~15 s; PLE table streams (11.5 GB on SSD, 199 MiB row cache, routed experts 16.6 GiB in memory); 37-prompt/97-output request: 58-70 tok/s decode, ~185 tok/s prefill. The same branch build on .79: 67.2 tok/s decode, 184.6 tok/s prefill.
- Both nodes are MacBook Pro 18,3 (Apple M1 Pro, 8 cores, 14 GPU cores, 32 GB, GPU family 7); Thunderbolt bridge: .79 10.55.0.1, .95 10.55.0.2, ~1 ms round trip.

## Review Focus

- The head's GPU never waits on the stage's network: a stalled stage must not kill the command buffer with a GPU timeout (the wait is a host step on a shared event, bounded by a CPU timeout).
- A stage that stops answering mid-generation: the request ends with an error naming it, and the head's next request fails fast rather than hanging.
- Sequence state stays right across the split: KV growth, checkpoints (restore mid-prefill), a sequence dropped and reused, a verify with pending rows.
- Rows of a prefill chunk (thousands) and of a decode step (one) both travel with one hand-off per pass, and the byte counts on both sides agree (`xb`, `yb`, `ib` per row).
- A Mac left alone behaves as before: no split, no stage, no extra wait; and a split whose files differ between the Macs is refused before any layer runs.
- Two nodes of 32 GB: the placement must hold SC117's 11 GB streamed table on the head and give each Mac a run of layers whose experts fit its budget.

---
### Task 1: The split's wire protocol (`server/stage_wire.py`)

**Files:**
- Create: `server/stage_wire.py`
- Modify: `dev/tools/package.py` (`SERVER_FILES` gains `stage_wire.py`, beside `cluster.py`)
- Test: `dev/tests/server/test_stage_wire.py`

**Interfaces:**
- Consumes: nothing (standard library only: `struct`).
- Produces:
  - `MAGIC: int = 0x5049504B` ("KPIP") and `WIRE_PROTO: int = 1`.
  - `HEADER = struct.Struct("<IHH I iiii ii I Q 4I")` (64 bytes little-endian): fields `magic, op, flags, id, seq, pos, rows, n_pend, a, b, reserved, bytes, pad` (pad: 4 uint32).
  - Op constants `HELLO=1, STEP=2, PREFILL=3, VERIFY=4, NEW_SEQ=10, GROW=11, DROP_KV=12, RESET=13, NEW_CKPT=14, SAVE=15, RESTORE=16, FLUSH=17, ROPE=18, PING=19` and `FAIL=1` (a flag).
  - `is_pass(op: int) -> bool` (STEP, PREFILL or VERIFY).
  - `encode(op: int, *, flags: int = 0, id: int = 0, seq: int = -1, pos: int = 0, rows: int = 0, n_pend: int = 0, a: int = 0, b: int = 0, payload: bytes = b"") -> bytes` (header + payload; `bytes` is `len(payload)`).
  - `read_header(sock) -> tuple[int, ...] | None`: reads one 64-byte header from a socket, returns `HEADER.unpack`'s fields, or None at a clean end before any byte.
  - `read_exact(sock, n: int) -> bytes`: exactly n bytes (short at the end -> the bytes read).
  - `read_message(sock) -> tuple[tuple[int, ...], bytes] | None`: a header and its payload.
  - `write_all(sock, *parts: bytes) -> bool`: sends every part, False on an error.
  - A `Header` named-tuple-like view `Header(fields)` with `.op`, `.flags`, `.id`, `.seq`, `.pos`, `.rows`, `.n_pend`, `.a`, `.b`, `.payload_bytes`.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_stage_wire.py
import socket
import unittest

from server import stage_wire as wire


class RoundTripTests(unittest.TestCase):
    def pair(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        return left, right

    def test_a_message_round_trips_with_its_fields_and_payload(self):
        left, right = self.pair()
        self.assertTrue(wire.write_all(left, wire.encode(wire.PREFILL, id=7, seq=3, pos=128, rows=2048,
                                                         n_pend=2, a=1, b=5, payload=b"rows")))
        header, payload = wire.read_message(right)
        self.assertEqual(header.op, wire.PREFILL)
        self.assertEqual((header.id, header.seq, header.pos, header.rows, header.n_pend), (7, 3, 128, 2048, 2))
        self.assertEqual((header.a, header.b), (1, 5))
        self.assertEqual(header.payload_bytes, 4)
        self.assertEqual(payload, b"rows")

    def test_the_header_is_64_bytes(self):
        self.assertEqual(wire.HEADER.size, 64)
        self.assertEqual(len(wire.encode(wire.PING)), 64)

    def test_a_failed_header_flag_reads_back(self):
        left, right = self.pair()
        wire.write_all(left, wire.encode(wire.GROW, flags=wire.FAIL, seq=1, a=4096))
        header, payload = wire.read_message(right)
        self.assertTrue(header.failed)
        self.assertEqual(payload, b"")

    def test_a_clean_end_reads_none(self):
        left, right = self.pair()
        left.close()
        self.assertIsNone(wire.read_message(right))

    def test_a_truncated_header_reads_none(self):
        left, right = self.pair()
        left.sendall(b"KP")
        left.close()
        self.assertIsNone(wire.read_header(right))

    def test_is_pass_names_only_the_three_pass_ops(self):
        self.assertTrue(all(wire.is_pass(op) for op in (wire.STEP, wire.PREFILL, wire.VERIFY)))
        self.assertFalse(any(wire.is_pass(op) for op in (wire.HELLO, wire.PING, wire.GROW)))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_wire -v` (with the Bash tool's sandbox off: `dangerouslyDisableSandbox: true`; the sandbox blocks socket creation)
Expected: FAIL, `ModuleNotFoundError: No module named 'server.stage_wire'`.

- [ ] **Step 3: Implement `server/stage_wire.py`**

The header format is `"<IHH I iiii ii I Q 4I"`: the magic, the op and flags (uint16 each), the message id, seq, pos, rows and n_pend (int32), a and b (int32), a reserved uint32, the payload's byte count (uint64) and four uint32 of padding, 64 bytes in all. `Header` is a `typing.NamedTuple` of those fields with a `failed` property (`bool(flags & FAIL)`) and `payload_bytes`; `read_header` reads exactly 64 bytes (`read_exact`), returns None when none arrived, and raises `ValueError` on a short read or another magic; `read_message` reads the header and its payload.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_wire -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Add `stage_wire.py` to the runtime's file list and run its test**

`dev/tools/package.py`: add `"stage_wire.py",` to `SERVER_FILES` after `"cluster.py",`.
Run: `.venv/bin/python -m unittest dev.tests.tools.test_package -v`
Expected: PASS (the allowlist test finds every server module listed).

- [ ] **Step 6: Lint and commit**

Run: `.venv/bin/python -m ruff check --config dev/ruff.toml server install dev` and `.venv/bin/python -m ruff format --check --config dev/ruff.toml server install dev`
Expected: clean.

```bash
git add server/stage_wire.py dev/tests/server/test_stage_wire.py dev/tools/package.py
git commit -m "feat(cluster): the layer split's wire protocol"
```

### Task 2: `Link`, the head's side of the split (`server/stage_link.py`)

**Files:**
- Create: `server/stage_link.py`
- Modify: `dev/tools/package.py` (`SERVER_FILES` gains `stage_link.py` after `stage_wire.py`)
- Test: `dev/tests/server/test_stage_link.py`

**Interfaces:**
- Consumes: `stage_wire` (Task 1: `encode`, `read_message`, `write_all`, `HELLO`, `NEW_SEQ`, `GROW`, `DROP_KV`, `RESET`, `NEW_CKPT`, `SAVE`, `RESTORE`, `FLUSH`, `ROPE`, `PING`, `FAIL`, `WIRE_PROTO`).
- Produces:
  - `class StageInfo` (dataclass): `addr: str`, `name: str = ""`, `lo: int = 0`, `hi: int = 0`, `rows: int = 0`, `mem: float = 0.0`, `gbs: float = 0.0`, `fixed: bool = False`.
  - `class LinkError(Exception)`.
  - `class Link`: `Link(stages: list[str], model_dir: str, *, row_bytes: tuple[int, int, int], identity: str = "", timeout: float = 60.0, connect_timeout: float = 10.0)`; `connect() -> None` (handshake every stage in ring order, filling `first`, `rows`, `stages_info`, `rtt_ms`; raises `LinkError` with the reason); `first -> int` (the layers the head holds, `[0, first)`); `rows() -> int`; `pass_(kind: int, *, seq: int, pos: int, rows: int, n_pend: int = 0, snap: int = -1, snap_row: int = 0, x: memoryview, y: memoryview, inj: memoryview) -> bool` (sends one pass and waits for its rows back into the same buffers; False once lost); `new_seq(limit: int) -> int`; `grow(seq: int, need: int) -> int` (the positions the stages hold, or -1); `drop_kv(seq: int)`; `reset(seq: int)`; `new_checkpoint() -> int`; `save(seq: int, ckpt: int, pos: int)`; `restore(seq: int, ckpt: int)`; `flush(seq: int, n_pend: int)`; `rope(seq: int, rope_n: int, rope_delta: int, table: bytes)`; `lost() -> str`; `rtt_ms -> float`; `close() -> None`.
  - `read_stage(addr: str, model_dir: str, identity: str = "", timeout: float = 2.0) -> StageInfo | None`: reads a stage's `/cluster` (its `stage_port`, `name`) and asks it over the wire (HELLO with `query: true`) for its memory, bandwidth, rows and layers; None when it does not answer.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_stage_link.py
import json
import socket
import threading
import time
import unittest

from server import stage_link, stage_wire as wire


class FakeStage:
    """A stage over a socket pair: reads the head's messages and answers them."""

    def __init__(self, lo, hi, rows=2048, mem=20e9, gbs=200.0, fail_hello=False):
        self.lo, self.hi, self.rows, self.mem, self.gbs = lo, hi, rows, mem, gbs
        self.fail_hello = fail_hello
        self.received = []
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.port = self.listener.getsockname()[1]
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        conn, _ = self.listener.accept()
        with conn:
            while True:
                message = wire.read_message(conn)
                if message is None:
                    return
                header, payload = message
                self.received.append((header, payload))
                if header.op == wire.HELLO:
                    body = json.dumps({"proto": wire.WIRE_PROTO, "name": "stage", "mem": self.mem,
                                       "gbs": self.gbs, "rows": self.rows,
                                       "lo": self.lo, "hi": self.hi}).encode()
                    if self.fail_hello:
                        header = wire.Header(*wire.HEADER.unpack(wire.encode(
                            header.op, flags=wire.FAIL, id=header.id)[:64]))
                    wire.write_all(conn, wire.encode(header.op, flags=header.flags, id=header.id, payload=body))
                elif wire.is_pass(header.op):
                    # The rows come back as they went, to the same buffers' reader.
                    wire.write_all(conn, wire.encode(header.op, id=header.id, rows=header.rows,
                                                     payload=payload))
                else:
                    wire.write_all(conn, wire.encode(header.op, id=header.id, a=4096))

    def close(self):
        self.listener.close()


class LinkTests(unittest.TestCase):
    def link(self, stage):
        self.addCleanup(stage.close)
        link = stage_link.Link([f"127.0.0.1:{stage.port}"], "/model", row_bytes=(8, 4, 2), timeout=5.0)
        link.connect()
        self.addCleanup(link.close)
        return link

    def test_connect_reads_the_stages_layers_and_rows(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        self.assertEqual(link.first, 10)
        self.assertEqual(link.rows(), 2048)
        self.assertEqual(link.stages_info[0].lo, 10)

    def test_a_failed_handshake_raises_with_its_reason(self):
        stage = FakeStage(lo=10, hi=40, fail_hello=True)
        self.addCleanup(stage.close)
        link = stage_link.Link([f"127.0.0.1:{stage.port}"], "/model", row_bytes=(8, 4, 2), timeout=5.0)
        with self.assertRaises(stage_link.LinkError):
            link.connect()

    def test_a_pass_sends_its_rows_and_gets_them_back(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        x, y, inj = memoryview(b"a" * 16), memoryview(b"b" * 8), memoryview(b"c" * 4)
        self.assertTrue(link.pass_(wire.STEP, seq=0, pos=1, rows=1, x=x, y=y, inj=inj))
        header, payload = stage.received[-1]
        self.assertEqual(header.rows, 1)
        self.assertEqual(payload, b"a" * 16 + b"b" * 8 + b"c" * 4)

    def test_sequence_calls_carry_their_answers(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        self.assertEqual(link.new_seq(4096), 0)
        self.assertEqual(link.grow(0, 8192), 4096)

    def test_a_stage_that_stops_answering_is_lost(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        stage.listener.close()
        link._conn.shutdown(socket.SHUT_RDWR)
        self.assertFalse(link.pass_(wire.STEP, seq=0, pos=1, rows=1, x=memoryview(b"a" * 16),
                                    y=memoryview(b"b" * 8), inj=memoryview(b"c" * 4)))
        self.assertNotEqual(link.lost(), "")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_link -v` (sandbox off)
Expected: FAIL, `ModuleNotFoundError: No module named 'server.stage_link'`.

- [ ] **Step 3: Implement `server/stage_link.py`**

One TCP connection to the first stage, which passes each message on around the ring and back (Task 3's stage does the passing). The handshake sends `HELLO` with a JSON body `{"proto": WIRE_PROTO, "digest": identity, "row_bytes": [xb, yb, ib], "query": false, "chain": [the later stages' addresses], "assign": [[lo, hi], ...]}` and reads the reply, a JSON body with `name`, `mem`, `gbs`, `rows`, `stages` (a list of `{name, lo, hi, rows}`), or an `error` with the `FAIL` flag. Each message takes an id from a counter; the reader takes the reply of the message in flight (the ring answers in order) and fills its caller's wait. A pass's payload is the x, y and inj rows concatenated, sent from their buffers and read back into them; the reply carries the same rows, which the reader copies back in place. A socket error, a timeout or a `FAIL` on a pass ends the link: `lost()` says why (the stage's name and what failed) and every later call returns at once (pass: False; grow: -1; others nothing).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_link -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Add `stage_link.py` to the runtime's file list, lint and commit**

Add `"stage_link.py",` to `SERVER_FILES` in `dev/tools/package.py` after `"stage_wire.py",`.
Run: `.venv/bin/python -m unittest dev.tests.tools.test_package` and the ruff check/format commands over `server install dev`; Expected: clean.

```bash
git add server/stage_link.py dev/tests/server/test_stage_link.py dev/tools/package.py
git commit -m "feat(cluster): Link, the head's side of a layer split"
```

### Task 3: The stage's server loop (`server/stage_server.py`)

**Files:**
- Create: `server/stage_server.py`
- Modify: `server/stage_wire.py` (`read_exact`/`read_header`/`read_message` take `timeout=None`: with a timeout the socket waits that long per read, with None it blocks, which a long-lived stage needs), `dev/tools/package.py` (`SERVER_FILES` gains `stage_server.py`)
- Test: `dev/tests/server/test_stage_server.py`, one more case in `dev/tests/server/test_stage_wire.py`

**Interfaces:**
- Consumes: `stage_wire` (Task 1).
- Produces:
  - `class StageInfo` (dataclass): `name: str`, `lo: int`, `hi: int`, `rows: int`, `mem: float`, `gbs: float`, `fixed: bool`.
  - `class StageServer`: `StageServer(host: str, port: int, info: StageInfo, layers, *, identity: str = "", hello_timeout: float = 60.0, on_status=None)`; `layers` answers the head's handshake: `layers(assign: list[tuple[int, int]]) -> tuple[int, int]` (the run this stage will hold, raising `StageError` with the reason when it cannot); `serve_forever() -> None` (listens once, then one head at a time until `stop()`); `bound_port -> int`; `stop() -> None`; `error -> str`.
  - `class StageError(Exception)`; `class HeadLeft(Exception)`.
  - `class HeadSession`: what a served head's messages do to the stage: `HeadSession(conn, layers, identity, on_status=None)`; `handle(header, payload) -> bool` (False when the session ends); the calls `new_seq`, `grow`, `drop_kv`, `reset`, `new_ckpt`, `save`, `restore`, `flush`, `rope` that a runtime-side `StageModel` protocol answers.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_stage_server.py
import json
import socket
import threading
import unittest

from server import stage_server, stage_wire as wire


class EchoModel:
    """A StageModel that keeps sequences by id and runs no layers."""

    def __init__(self):
        self.sequences = {}
        self.payloads = []

    def new_seq(self, limit):
        self.sequences[len(self.sequences)] = limit
        return len(self.sequences) - 1

    def grow(self, seq, need):
        return need if seq in self.sequences else -1

    def drop_kv(self, seq):
        self.sequences.pop(seq, None)

    def reset(self, seq):
        pass

    def new_checkpoint(self):
        return 0

    def save(self, seq, ckpt, pos):
        pass

    def restore(self, seq, ckpt):
        pass

    def flush(self, seq, n_pend):
        pass

    def rope(self, seq, rope_n, rope_delta, table):
        pass

    def run_pass(self, header, payload):
        """Runs a pass: the state after the stage's layers, x alone for a prefill."""
        self.payloads.append(payload)
        return payload[: header.rows * 28] if header.op == wire.PREFILL else payload


class StageServerTests(unittest.TestCase):
    def start(self, held=(5, 10)):
        answered = []

        def layers(assign):
            answered.append(assign)
            return held

        server = stage_server.StageServer(
            "127.0.0.1", 0, stage_server.StageInfo(name="stage", lo=5, hi=10, rows=64),
            layers, identity="abc")
        server.model = EchoModel()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.stop)
        self.addCleanup(thread.join, 5)
        return server, answered

    def connect(self, server):
        conn = socket.create_connection(("127.0.0.1", server.bound_port), timeout=5)
        self.addCleanup(conn.close)
        return conn

    def hello(self, conn, **fields):
        body = json.dumps({"proto": wire.WIRE_PROTO, "digest": "abc", **fields}).encode()
        wire.write_all(conn, wire.encode(wire.HELLO, id=1, payload=body))
        header, payload = wire.read_message(conn)
        return header, json.loads(payload) if payload else {}

    def test_the_handshake_answers_its_layers_and_the_heads_assignment(self):
        server, answered = self.start()
        header, answer = self.hello(self.connect(server), assign=[[5, 10]])
        self.assertFalse(header.failed)
        self.assertEqual(answer["stages"], [{"name": "stage", "lo": 5, "hi": 10, "rows": 64}])
        self.assertEqual(answered, [[(5, 10)]])

    def test_a_query_answers_what_the_stage_is_and_ends(self):
        server, _ = self.start()
        conn = self.connect(server)
        header, answer = self.hello(conn, query=True)
        self.assertEqual((answer["name"], answer["rows"]), ("stage", 64))
        self.assertIsNone(wire.read_message(conn))

    def test_a_changed_identity_is_refused(self):
        server, _ = self.start()
        header, answer = self.hello(self.connect(server), digest="other")
        self.assertTrue(header.failed)
        self.assertIn("differ", answer["error"])

    def test_sequence_messages_reach_the_model_and_answer(self):
        server, _ = self.start()
        conn = self.connect(server)
        self.hello(conn)
        wire.write_all(conn, wire.encode(wire.NEW_SEQ, id=2, a=4096))
        header, _ = wire.read_message(conn)
        self.assertEqual(header.seq, 0)
        wire.write_all(conn, wire.encode(wire.GROW, id=3, seq=0, a=8192))
        header, _ = wire.read_message(conn)
        self.assertEqual(header.b, 8192)

    def test_a_pass_answers_its_rows(self):
        server, _ = self.start()
        conn = self.connect(server)
        self.hello(conn)
        rows = b"r" * 28
        wire.write_all(conn, wire.encode(wire.STEP, id=2, seq=0, rows=1, payload=rows))
        header, payload = wire.read_message(conn)
        self.assertEqual(payload, rows)
        self.assertEqual(server.model.payloads, [rows])

    def test_a_layers_refusal_answers_failed(self):
        def layers(assign):
            raise stage_server.StageError("no layers fit")

        server = stage_server.StageServer("127.0.0.1", 0, stage_server.StageInfo(name="s", lo=0, hi=1, rows=8), layers)
        server.model = EchoModel()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.stop)
        header, answer = self.hello(self.connect(server))
        self.assertTrue(header.failed)
        self.assertEqual(answer["error"], "no layers fit")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_server -v` (sandbox off)
Expected: FAIL, `ModuleNotFoundError: No module named 'server.stage_server'`.

- [ ] **Step 3: Implement `server/stage_server.py`**

`StageServer.serve_forever` binds (sets `bound_port`), listens, accepts one connection at a time and runs a `HeadSession` on it, then waits for the next; `stop()` closes the listener and the connection. The session's first message is `HELLO` (within `hello_timeout`): with `query: true` it answers `{"name", "mem", "gbs", "rows", "lo", "hi", "fixed"}` and ends; otherwise it checks `proto` and the digest (a difference: `FAIL` with an error naming the files), calls `layers(assign)` (a `StageError`: `FAIL` with its message), answers `{"stages": [{"name", "lo", "hi", "rows"}], "first": <the head's layers>}`, and serves the head's messages until its end: passes go to `model.run_pass` and answer their rows (a prefill's x alone), the sequence ops to the model's calls answering in the header (`NEW_SEQ`: `seq`; `GROW`: `b` or `FAIL`; `NEW_CKPT`: `a`), and the rest are passed on with an empty payload. The default `head_layers` for `"first"` is the session's layers' `lo`, which the head reads.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_server dev.tests.server.test_stage_wire -v`
Expected: PASS.

- [ ] **Step 5: Add `stage_server.py` to the runtime's file list, lint and commit**

Add `"stage_server.py",` to `SERVER_FILES` after `"stage_link.py",`; run the package test and ruff over `server install dev`.

```bash
git add server/stage_server.py server/stage_wire.py dev/tests/server/test_stage_server.py dev/tests/server/test_stage_wire.py dev/tools/package.py
git commit -m "feat(cluster): the stage server of a layer split"
```

### Task 4: Placement of layers over Macs (`server/stage_place.py`)

**Files:**
- Create: `server/stage_place.py`
- Modify: `dev/tools/package.py` (`SERVER_FILES` gains `stage_place.py`)
- Test: `dev/tests/server/test_stage_place.py`

**Interfaces:**
- Consumes: nothing (pure arithmetic; standard library only).
- Produces:
  - `class Member` (dataclass): `name: str`, `mem: float` (bytes it may use), `gbs: float` (memory bandwidth, 0 when unknown).
  - `class LayerCost` (dataclass): `weights: float`, `decode: float` (bytes held, bytes read a token).
  - `class Placement` (dataclass): `fits: bool = False`, `ms: float = 0.0`, `lo: list[int] = field(default_factory=list)` (a member's run starts at `lo[i]` and ends at `lo[i + 1]`; `lo` has one entry more than the members, ending at the layer count), `held: list[float]` (each member's bytes held).
  - `place(layers: list[LayerCost], head: LayerCost, min_head: int, members: list[Member]) -> Placement`: the fastest pass (each member's layers' decode bytes over its bandwidth, one member after another, the network hop left out), with each member holding at least one layer (the head `min_head`), under each member's memory, and where passes tie the one whose least free memory is largest.

- [ ] **Step 1: Write the failing test**

```python
# dev/tests/server/test_stage_place.py
import unittest

from server import stage_place


class PlaceTests(unittest.TestCase):
    def test_layers_go_where_the_pass_is_fastest(self):
        # Two Macs, the second twice as fast: it takes every layer it can,
        # and the head keeps its minimum.
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(6)]
        members = [stage_place.Member("head", mem=1e9, gbs=100), stage_place.Member("stage", mem=1e9, gbs=200)]
        p = stage_place.place(layers, stage_place.LayerCost(0, 0), 1, members)
        self.assertTrue(p.fits)
        self.assertEqual(p.lo, [0, 1, 6])

    def test_a_member_that_cannot_hold_a_layer_is_no_placement(self):
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(4)]
        members = [stage_place.Member("head", mem=50, gbs=100), stage_place.Member("stage", mem=1e9, gbs=100)]
        self.assertFalse(stage_place.place(layers, stage_place.LayerCost(0, 0), 1, members).fits)

    def test_the_head_keeps_its_minimum(self):
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(4)]
        members = [stage_place.Member("head", mem=1e9, gbs=100), stage_place.Member("stage", mem=1e9, gbs=100)]
        p = stage_place.place(layers, stage_place.LayerCost(0, 0), 2, members)
        self.assertGreaterEqual(p.lo[1], 2)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_place -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'server.stage_place'`.

- [ ] **Step 3: Implement `server/stage_place.py`**

A dynamic program over (member, layers placed) as kapitsa's `place()`: `best[i][k]` is the least pass time of members `0..i-1` holding layers `[0, k)`, `from[i][k]` where member `i-1`'s run starts, and a slack tiebreak (the least free memory over the members, larger better). A member's run `[a, b)` costs `(head.decode if i == 0 else 0) + (prefix_decode[b] - prefix_decode[a])` over its bandwidth (`gbs` or the slowest member's when 0), and holds `(head.weights if i == 0 else 0) + prefix_weights[b] - prefix_weights[a]` bytes, which must stay within its `mem`. With no placement for every member, `fits` is False.

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/python -m unittest dev.tests.server.test_stage_place -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Add `stage_place.py` to the runtime's file list, lint and commit**

```bash
git add server/stage_place.py dev/tests/server/test_stage_place.py dev/tools/package.py
git commit -m "feat(cluster): place a split's layers over the Macs"
```

### Task 5: The runtime's split (`Remote`, the layer range, the hop, the stage's passes)

**Status 2026-12-20 (later):** the stage's side is in too (53d4cf21): a
stage loads only its run of layers (the target loader's window), numbers its
weights, counters, QSA pending keys and spilled history by the trunk layer,
keeps no head, and runs its passes with the rows the wire carries; the head
keeps its first layers with the mix and head after the hop. The server has
`--split/--stage/--split-layers`, the stage's port and head in its peer
record, the pairing functions, and the launcher's `stage` command. Not yet
done: the head's placement of the layers over the Macs (it takes its first
stage's run as assigned), the pairing wiring in a start, a split's pass over
more than one stage, docs, and the two-node test.

**Status 2026-12-20:** the wire, connection and hop are done (commit 2a0eff0e):
`runtime/model/SplitWire.hpp` (the native wire), `runtime/model/Remote.{hpp,cpp}`
(`Remote` and `SocketRemote` over a connected socket), `Qwen4ExpTarget`'s
`setSplit(lo, hi, remote)` with `layerLo()/layerHi()`, a hop after the head's last
layer (a host step that waits for the GPU's own event signal, then does the hop),
`defersCombine` stopping at the boundary, and `--split-lo/--split-hi/--split-peer`
parsed into `RuntimeContext` through `RuntimeResources` and `main.mm`. Its test
`dev/tests/engine/split_remote_test.cpp` passes (`make build/engine-tests/split-remote`),
and the full CPU engine suite passed on the tree.

**Files:**
- Modify: `runtime/model/Remote.{hpp,cpp}` (connect by address), `runtime/model/Qwen4ExpTarget.{hpp,cpp}` (the stage's passes), `runtime/model/Runtime.cpp` (pass-by-pass over a split), `runtime/main.mm` (the `stage-native` command)
- Test: `dev/tests/engine/split_remote_test.cpp` (extend), `dev/tests/engine/` as the runtime's tests are built

**Interfaces:**
- Consumes: `split::Header` and its ops (SplitWire.hpp), `Remote` (Task 5's first part), `Qwen4ExpTarget::PrefillStep` and `addPrefillLayers`.
- Produces:
  - `SocketRemote::connect(host: std::string, port: uint16_t) -> std::optional<std::string>`: opens the TCP connection (`getaddrinfo`, `::connect`), returning why not. The engine connects itself: the server starts it with `subprocess.Popen` and no descriptor to pass.
  - `Qwen4ExpTarget::encodeStage(metal::CommandGraph &graph, uint32_t rows, int pos, split::Op kind)` on a stage: runs layers `[lo_, hi_)` on the rows the head sent, in this Mac's own buffers.
  - `stage-native MODEL_DIRECTORY HOST PORT` (main.mm, NativeArguments): the stage's engine: connects to its head, loads `[lo, hi)` only, and serves its passes.

- [ ] **Step 1: Write the failing tests**

```cpp
// added to dev/tests/engine/split_remote_test.cpp
// The head's connection to a stage listening on a TCP port: the same handshake
// and pass as over the socket pair, connected by address.
int tcp_fds[2] = {-1, -1};
// (a listener on 127.0.0.1:0, a thread accepting it and running `stage`)
```

And the stage's encode: a test that builds a `Qwen4ExpTarget` fixture (the runtime's own test fixtures) with `setSplit(lo, hi, nullptr)` and checks that `encodeStage` of 2 rows runs exactly the layers `[lo, hi)` (a command's dispatch count matches the whole target's for the same range) and leaves the rows where the head reads them.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `make build/engine-tests/split-remote && ./build/engine-tests/split-remote`
Expected: FAIL to compile (`SocketRemote::connect` and `encodeStage` do not exist).

- [ ] **Step 3: Implement**

- `SocketRemote::connect(host, port)`: `getaddrinfo` for `AF_INET`, `SOCK_STREAM`; `socket()`, `::connect`; on failure return `errno`'s message. `main.mm` calls it for `--split-peer HOST:PORT` before the engine starts and passes the fd's `SocketRemote`.
- `encodeStage`: in `Qwen4ExpTarget`, a method that builds a one-chunk step of `rows` rows from this Mac's prefill buffers (no lane state: the rows come from the wire), runs `addPrefillLayers` over `{lo_, hi_}`, and leaves x/y/inj where `SocketRemote` reads and writes them.
- `Runtime`: when the target is a split, run its passes one at a time (a pass per layer range, `passLayers` over `[lo_, hi)`), each a full command (encode, submit, wait) so a hop's host step is never inside a command the GPU runs ahead of; a stage's pass is `encodeStage` on the rows read from the wire. In the decode step, lanes stay within `Link::rows()`; with more requests than that, they queue.
- `stage-native`: parse `MODEL_DIRECTORY HOST PORT`, connect to the head (HELLO as the stage server's, Task 3, over the same wire), load `[lo, hi)` from the head's assignment, then serve: read a pass, `encodeStage`, write the rows back.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `make build/engine-tests/split-remote && ./build/engine-tests/split-remote` and `make test-engine-cpu`
Expected: PASS, and no engine suite fails.

- [ ] **Step 5: Commit**

```bash
git add runtime/ dev/tests/engine/
git commit -m "feat(engine): run a split's passes on a head and a stage"
```

### Task 6: The server's split (`--split`, `splash stage`, pairing, the stage's record)

**Files:**
- Modify: `server/server.py` (`--split`, `--stage`, `cluster_info`'s stage fields, `_start_cluster`), `server/cluster.py` (`pick_pair`, `pick_head_for_stage`), `install/launcher.py` (`serve --split`, the `stage` command), `dev/tests/server_fixtures.py` (`main_args` gains the defaults)
- Test: `dev/tests/server/test_cluster.py`, `dev/tests/server/test_cluster_routes.py`, `dev/tests/install/test_launcher_cluster.py`

**Interfaces:**
- Consumes: `stage_link.Link`, `stage_place.place`, `cluster.PeerInfo`, the engine's `--split-lo/--split-hi/--split-peer`.
- Produces:
  - `cluster.pick_pair(peers, model, max_rtt_ms=15.0) -> PeerInfo | None`: the peer that streams the same model, answers, and is within the round trip; the earliest started (`since`, then `id`) wins.
  - `cluster.pick_head_for_stage(peers, model, max_rtt_ms=15.0) -> PeerInfo | None`: the earliest peer that runs the model alone and streamed.
  - `PeerInfo.stage_port` and `stage_of` set by `cluster_info`: a server running a stage reports the stage's port and its head's id (the `splash cluster` table's `stage` line).
  - `serve --split HOST:PORT,...`: this Mac is the head of a split whose stages are those addresses (the engine gets `--split-lo 0 --split-hi <placed> --split-peer <first stage>`).
  - `splash stage --model M [--layers A-B] [--port 9330] [--host H] [--mem-budget GB]`: this Mac serves a stage (the engine gets `--split-lo <lo> --split-hi <hi>` and `stage-native`).

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_cluster.py (add)
def test_pick_pair_takes_the_earliest_streaming_peer_within_the_round_trip(self):
    peers = [peer(whole=False, model="m:4bit", rtt_ms=30), peer(whole=False, model="m:4bit", rtt_ms=2, since=5),
             peer(whole=False, model="m:4bit", rtt_ms=2, since=1)]
    self.assertEqual(cluster.pick_pair(peers, "m:4bit").since, 1)

def test_pick_head_for_stage_skips_a_head_that_is_not_streamed_alone(self):
    peers = [peer(whole=True), peer(whole=False, routes_to="x"), peer(whole=False, rtt_ms=3, since=9)]
    self.assertEqual(cluster.pick_head_for_stage(peers, "m:4bit").since, 9)
```

And, from the split's record: a server with a stage attached reports `stage_port` and `stage_of` in `/cluster`; the launcher's `stage` command parses (`--layers 10-30`) and builds the engine's line with `stage-native` and `--split-lo/--split-hi`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m unittest dev.tests.server.test_cluster dev.tests.install.test_launcher_cluster -v` (sandbox off)
Expected: FAIL (`pick_pair` is not a function, `stage` is not a command).

- [ ] **Step 3: Implement**

- `cluster.py`: the two functions (pure, the `PeerInfo` fields).
- `server.py`: `--split` (append of `HOST:PORT`, default []); in `_start_cluster`, with stages, `Link` connects (Task 2), the placement (Task 4) gives each Mac its run from `StageInfo` (`mem`, `gbs`) and this Mac's own budget, and the engine's command gains the split arguments (the head's `[0, first)` and the connection to the first stage); a `--stage` server reports `stage_port`/`stage_of` in `cluster_info`. When no stages are given and this Mac streams the model, pairing: `pick_pair` finds a peer, this Mac asks to be its stage (`--stage` with the head's address) or, when it started first, becomes the head with that peer as its stage.
- `launcher.py`: `serve --split` passed through; the `stage` command with `--model/--layers/--port/--host/--mem-budget` building the server's line with `--stage` and the engine's `stage-native`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: the same unittest command.
Expected: PASS

- [ ] **Step 5: Gates and commit**

Run: `PYTHON=.venv/bin/python make architecture-check`, ruff check and format over `server install dev`; Expected: clean.

```bash
git add server/ install/ dev/tests/
git commit -m "feat(cluster): splash stage, serve --split and pairing"
```

### Task 7: Docs, gates and the whole-branch review

**Files:**
- Modify: `docs/server.md` (the split in "Several Macs": `splash stage`, `serve --split`, what pairs, the row widths the split keeps)
- Test: none new; the gates.

- [ ] **Step 1: The docs.**

Add to `docs/server.md`'s Several Macs section: two Macs that each stream the model pair on their own (`splash stage` on one, `serve --split` on the head, or nothing: they pair), each holds a run of the layers, a pass goes around the ring once, and a prefill's rows cross the network (a 2048-row chunk is hundreds of MB, so Thunderbolt is the link for it). Name `server/stage_wire.py`, `server/stage_link.py`, `server/stage_server.py` and `server/stage_place.py` as the files.

- [ ] **Step 2: The gates.**

Run: `.venv/bin/python -m unittest dev.tests.server.test_cluster dev.tests.server.test_discovery dev.tests.server.test_router dev.tests.server.test_cluster_routes dev.tests.server.test_stage_wire dev.tests.server.test_stage_link dev.tests.server.test_stage_server dev.tests.server.test_stage_place dev.tests.install.test_launcher_cluster` (sandbox off)
Run: `PYTHON=.venv/bin/python make architecture-check` and the ruff check/format over `server install dev`; Expected: PASS.

- [ ] **Step 3: Commit, review, and the two-node test.**

Commit the docs; then the whole-branch review of the split's commits on the most capable model, one fix round, and the two-node test over Thunderbolt: `splash stage` on .95, `serve --split 10.55.0.2:9330` on .79, the same 37/97-token request timed on each node alone and on the split, with the rows' byte counts and the ring's round trip in the log.

## Self-review notes
- Spec coverage: the wire (Task 1), the head's link (Task 2), the stage (Task 3), placement (Task 4), the runtime's layers and hop (Task 5), the server and pairing (Task 6), docs and the two-node test (Task 7). The spec's "the head can run alone again" is Task 5's lone-Mac case and Task 6's `lost()` handling.
- Type consistency: the header's fields are Task 1's `Header` on both sides; `Link.pass_` and the stage's `run_pass` agree on the reply sizes (x alone for a prefill); `StageInfo` is the stage's record in Task 2's `read_stage` and Task 3's handshake answer.
- Review Focus mapping: the GPU never waiting is Task 5's host event; a stage that stops answering is Task 2's lost test and Task 6's `lost()`; sequence state is Task 3's sequence tests and Task 5's checkpoint checks; rows and byte counts are Task 1's round trip and Task 2's pass test; a lone Mac is Task 5's last check.
