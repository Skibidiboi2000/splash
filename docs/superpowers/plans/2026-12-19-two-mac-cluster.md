# Two-Mac Clustering for Splash Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let two Macs running Splash work together the way Kapitsa's "Several Macs" does: each server advertises itself and its model on the LAN, a Mac that cannot hold the model whole forwards `/v1` requests to a Mac that can, and `splash cluster` lists the Macs it finds.

**Architecture:** All new code is Python in `server/` and `install/` (the plan's first milestone is routing + discovery, which needs no native code). A new `server/cluster.py` holds the peer record, its JSON shape and the selection rules (pure, offline-testable, ported from kapitsa's `src/cluster/cluster.cpp`). `server/discovery.py` registers/browses `_splash._tcp` through `dns_sd` (`DNSServiceRegister`/`DNSServiceBrowse`, in libSystem, reached with `ctypes`) and reads each peer's `GET /cluster` and `GET /health`. `server/router.py` forwards `/v1` requests to the chosen peer (a streaming relay). `server/server.py` gains `GET /cluster` and hooks routing into request dispatch. `install/launcher.py` gains `splash cluster`. Layer splitting across two Macs (kapitsa's `kapitsa stage`/`--split`) is out of scope for this plan: it requires native changes to the layer loop; a later plan can build on the peer record and wire here.

**Tech Stack:** Python 3.12–3.14, standard library only in `server/cluster.py`/`server/discovery.py` (ctypes to libSystem's DNS-SD, `socket`, `http.client`), existing Splash test harness (`unittest`, `dev/tests/server_fixtures.py`), ruff.

**Spec:** `docs/superpowers/plans/2026-12-19-two-mac-cluster-spec.md` (the "Several Macs" behavior, condensed from `https://github.com/nace-ai/kapitsa` `usage.md` §"Several Macs" and `src/cluster/{cluster,discovery}.{h,cpp}`, `src/server/route.cpp`, fetched 2026-12-19, plus Splash's `docs/server.md` §"Network and authentication" and `server/server.py`).

## Global Constraints

- Splash requires macOS 26.4+; Python 3.12–3.14 (`splash` wrapper's check).
- `server/` modules import each other relatively (`from . import cluster`); `install/` does too. `make architecture-check` enforces `server/` dependency layers: `cluster.py`, `discovery.py` and `router.py` are new modules outside the named layers, so they may import `errors`, `json_codec`, `diagnostics`, `connections` (the checker only forbids the listed pairs in `forbidden`). Do not import `server.server` from them.
- `install/launcher.py` and `server/serve_options.py` must stay standard-library-only (test `test_the_launcher_imports_only_the_standard_library`). `server/cluster.py` and `server/discovery.py` are imported by the server, not the launcher, so they may use `ctypes`.
- New `serve_options` flags must appear in `dev/tests/server/test_serve_options.py`'s `OPTIONS` table, and any flag shown in `splash serve --help` must be in `app/Sources/Splash/Preferences.swift` (`test_the_apps_launch_options_are_the_serve_options`). To avoid touching the Swift app in this plan, the new flags are launcher-only (like `--model`, `--model-dir`): defined on the launcher's `serve` parser, not in `SERVE_OPTIONS`.
- The default listener stays `127.0.0.1:8000`; `--host 0.0.0.0` is required to accept LAN connections, as today. `--private` (new) keeps a server out of discovery and routing.
- API paths and error shapes are upstream's (`docs/api.md` §Errors): a 503 uses `APIError(503, msg, code, retry_after=10)` so each dialect renders its own error shape.
- `make architecture-check` also checks that prose paths (like `server/cluster.py`) name real files; write real paths. This plan document and its spec name files the tasks create (`server/cluster.py`, `server/discovery.py`, `server/router.py`, the new test files), so the gate reports them missing until the task that creates them lands; run it from Task 6 on (or keep the plan files uncommitted until then — untracked files are scanned too, so expect the same lines until the files exist).
- Kapitsa's source files (`src/cluster/cluster.cpp`, etc.) are not in this repository; the plan quotes the rules they implement so no executor needs to fetch them.
- Ruff: `dev/ruff.toml`, `ruff check` and `ruff format --check` over `server install dev`.

## Review Focus

- A request arrives while the peer is asleep/off-network: must get a 503 with the API's own error shape and a Retry-After, never a hung connection or an unshaped 500.
- Peer serves a *different* model than the one requested: must not route there (`pick_server` matches model base name), and must not crash on a malformed `/cluster` body or Bonjour TXT record.
- A client disconnects mid-stream while the request is forwarded: the connection to the peer must close (cancelling its generation) and no server thread may leak.
- Two Splash servers on one Mac (different ports): discovery must list both and routing must pick deterministically (`rtt_ms`, then speed).
- A server started with `--api-key`: forwarded requests must carry the client's credentials (the key is the client's to send); the peer's own auth must not be bypassed or confused with the forwarder's.
- `--host 127.0.0.1` (the default) must never advertise a server others cannot reach (kapitsa: a loopback `--host` means private).

---

## File Structure

- `server/cluster.py` (new): the peer record (`PeerInfo`), TXT encode/decode, `/cluster` JSON `to_json`/`from_json`/`parse_cluster`, model name matching (`model_base`, `model_variant`, `precision_rank`), `pick_server`, `describe`, `how_it_runs`, `format_table`. Pure; no sockets.
- `server/discovery.py` (new): `this_mac()`, `new_id()`, `lan_address()`, `link_to()`, `named_peers()`, `add_peer()`, `Advertiser`, `Browser` over `dns_sd` via `ctypes`, plus `GET /cluster` and `GET /health` reads. Mirrors kapitsa `src/cluster/discovery.{h,cpp}`.
- `server/router.py` (new): `Router` — holds the `Browser` and the model this server would serve; `peer()` picks a peer for a request; `forward()` relays an HTTP request to a peer with streaming and cancellation.
- `server/server.py` (modify): `GET /cluster` route; dispatch `/v1` requests through a `Router` when routing is enabled and this server runs no model (or is not whole); startup wiring for `--private`, `--peer`, `--local`, `--cluster-route`; `/status` gains a `cluster` section.
- `server/serve_options.py` (modify): a `cluster` group constant/parser helper only if needed by the launcher; launcher-only flags live in `install/launcher.py`.
- `install/launcher.py` (modify): `serve --private/--peer/--local/--cluster-route` flags passed to the server; a new `splash cluster` subcommand (`--json`, `--watch`, `--peer`).
- `docs/server.md` (modify): a "Several Macs" section.
- Tests: `dev/tests/server/test_cluster.py`, `dev/tests/server/test_discovery.py`, `dev/tests/server/test_router.py`, `dev/tests/server/test_cluster_routes.py`, `dev/tests/install/test_launcher_cluster.py`.

---

### Task 1: Peer record and selection rules (`server/cluster.py`)

**Files:**
- Create: `server/cluster.py`
- Test: `dev/tests/server/test_cluster.py`

**Interfaces:**
- Consumes: nothing (pure module).
- Produces:
  - `class PeerInfo` (dataclass) with fields: `proto: int = 1`, `id: str = ""`, `name: str = ""`, `chip: str = ""`, `ram_gb: float = 0.0`, `budget_gb: float = 0.0`, `free_gb: float = 0.0`, `model: str = ""`, `whole: bool = False`, `tok_s: float = 0.0`, `version: str = ""`, `port: int = 0`, `host: str = ""`, `routes_to: str = ""`, `since: float = 0.0`, `rtt_ms: float = 0.0`, `link: str = ""`, `extra: dict = field(default_factory=dict)`.
  - `SERVICE_TYPE = "_splash._tcp"`, `PROTO = 1`, `kPairRttMs = 15.0`, `kMaxClusterBody = 64 << 10`, `kMaxClusterDepth = 8`.
  - `encode_txt(m: PeerInfo) -> bytes`, `decode_txt(data: bytes) -> PeerInfo`.
  - `to_json(m: PeerInfo) -> dict`, `from_json(j: object) -> PeerInfo`, `parse_cluster(body: bytes) -> PeerInfo | None`.
  - `model_base(model: str) -> str`, `model_variant(model: str) -> str`, `precision_rank(variant: str) -> int`.
  - `pick_server(peers: list[PeerInfo], model: str, runs_whole_here: bool) -> PeerInfo | None`.
  - `describe(m) -> str`, `how_it_runs(m) -> str`, `link_text(m) -> str`, `format_table(here: PeerInfo, servers: list[PeerInfo], width: int) -> list[str]`.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_cluster.py
import json
import unittest
from server import cluster
from server.cluster import PeerInfo


def peer(**kw):
    base = dict(id="a1", name="Studio", chip="Apple M3 Ultra", ram_gb=512,
                budget_gb=450, free_gb=100, model="qwen3.8-flash-next:4bit",
                whole=True, tok_s=80.0, version="1.8.2", port=8000,
                host="10.0.0.2", rtt_ms=2.0, link="Wi-Fi")
    base.update(kw)
    return PeerInfo(**base)


class TxtTests(unittest.TestCase):
    def test_txt_round_trips_the_short_fields(self):
        m = peer(model="qwen3.8-27b:4bit", whole=False, tok_s=61.0, ram_gb=64)
        back = cluster.decode_txt(cluster.encode_txt(m))
        self.assertEqual(back.proto, 1)
        self.assertEqual(back.id, "a1")
        self.assertEqual(back.model, "qwen3.8-27b:4bit")
        self.assertFalse(back.whole)
        self.assertEqual(back.ram_gb, 64)
        self.assertEqual(back.tok_s, 61)

    def test_txt_record_without_proto_is_not_a_splash_server(self):
        self.assertEqual(cluster.decode_txt(b"\x05id=abc").proto, 0)

    def test_txt_values_are_capped_at_255_bytes_per_string(self):
        m = peer(name="x" * 400)
        data = cluster.encode_txt(m)
        i = 0
        while i < len(data):
            n = data[i]
            self.assertLessEqual(n, 255)
            i += 1 + n


class JsonTests(unittest.TestCase):
    def test_json_round_trips_every_field_and_keeps_unknown_ones(self):
        m = peer()
        m.extra = {"future": 1}
        j = cluster.to_json(m)
        self.assertEqual(j["model"], m.model)
        self.assertEqual(j["future"], 1)
        self.assertEqual(cluster.from_json(j), m)

    def test_mistyped_fields_stay_at_defaults(self):
        m = cluster.from_json({"proto": "x", "port": -5, "whole": "yes", "rtt_ms": 1e9})
        self.assertEqual(m.proto, 0)
        self.assertEqual(m.port, 0)
        self.assertFalse(m.whole)
        self.assertEqual(m.rtt_ms, 0.0)

    def test_parse_cluster_refuses_oversized_deep_and_non_json_bodies(self):
        self.assertIsNone(cluster.parse_cluster(b"[" * 20 + b"]" * 20))
        self.assertIsNone(cluster.parse_cluster(b"not json"))
        oversized = b'{"id":"' + b"a" * (64 << 10) + b'"}'
        self.assertIsNone(cluster.parse_cluster(oversized))
        body = json.dumps(cluster.to_json(peer())).encode()
        self.assertEqual(cluster.parse_cluster(body).id, "a1")


class ModelNameTests(unittest.TestCase):
    def test_model_base_and_variant_split_at_the_colon(self):
        self.assertEqual(cluster.model_base("Qwen3.8-Flash-Next:4bit"), "qwen3.8-flash-next")
        self.assertEqual(cluster.model_variant("Qwen3.8-Flash-Next:4bit"), "4bit")
        self.assertEqual(cluster.model_variant("owner/repo"), "")
        self.assertEqual(cluster.model_base("owner/repo"), "owner/repo")

    def test_precision_rank_orders_variants(self):
        self.assertEqual(cluster.precision_rank("bf16"), 16)
        self.assertEqual(cluster.precision_rank("4bit"), 4)
        self.assertEqual(cluster.precision_rank("q2_0"), 2)
        self.assertEqual(cluster.precision_rank("16gb"), 2)
        self.assertEqual(cluster.precision_rank("mystery"), 0)


class PickServerTests(unittest.TestCase):
    def test_runs_whole_here_never_routes(self):
        self.assertIsNone(cluster.pick_server([peer()], "qwen3.8-flash-next:4bit", True))

    def test_picks_same_variant_then_lowest_rtt_then_fastest(self):
        a = peer(id="a", rtt_ms=5.0, tok_s=90)
        b = peer(id="b", rtt_ms=2.0, tok_s=50)
        self.assertEqual(cluster.pick_server([a, b], "qwen3.8-flash-next:4bit", False).id, "b")
        c = peer(id="c", rtt_ms=2.0, tok_s=70)
        self.assertEqual(cluster.pick_server([a, b, c], "qwen3.8-flash-next:4bit", False).id, "c")

    def test_prefers_same_variant_over_more_precise_other_variant(self):
        same = peer(id="same", model="qwen3.8-flash-next:4bit", rtt_ms=9.0)
        precise = peer(id="precise", model="qwen3.8-flash-next:bf16", rtt_ms=1.0)
        self.assertEqual(cluster.pick_server([precise, same], "qwen3.8-flash-next:4bit", False).id, "same")

    def test_skips_not_whole_not_answering_other_model_and_proxies(self):
        good = peer(id="good")
        for bad in (
            peer(id="streams", whole=False),
            peer(id="down", rtt_ms=-1),
            peer(id="other", model="qwen3.8-27b:4bit"),
            peer(id="proxy", routes_to="Studio"),
            peer(id="nohost", host=""),
            peer(id="noport", port=0),
        ):
            self.assertEqual(cluster.pick_server([bad, good], "qwen3.8-flash-next:4bit", False).id, "good", bad.id)

    def test_no_peer_returns_none(self):
        self.assertIsNone(cluster.pick_server([], "qwen3.8-flash-next:4bit", False))
        self.assertIsNone(cluster.pick_server([peer()], "", False))


class TextTests(unittest.TestCase):
    def test_describe_and_how_it_runs(self):
        self.assertEqual(cluster.describe(peer()), "Studio (M3 Ultra, 512 GB)")
        self.assertEqual(cluster.how_it_runs(peer()), "in memory")
        self.assertEqual(cluster.how_it_runs(peer(whole=False)), "streams from SSD")
        self.assertEqual(cluster.how_it_runs(peer(routes_to="Other")), "proxy")
        self.assertEqual(cluster.how_it_runs(peer(model="")), "")

    def test_format_table_lists_this_mac_first_then_others_by_name(self):
        here = peer(name="Here", host="127.0.0.1", link="this Mac")
        lines = cluster.format_table(here, [here, peer(name="b"), peer(name="A")], 120)
        self.assertIn("Mac", lines[0])
        self.assertIn("Here", lines[1])
        self.assertLess(lines[2].index("A "), lines[3].index("b "))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest dev.tests.server.test_cluster -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'server.cluster'`

- [ ] **Step 3: Implement `server/cluster.py`**

Port kapitsa's `src/cluster/cluster.cpp` rules: `encode_txt` writes length-prefixed `key=value` strings (255-byte cap) for `proto,id,model,whole,ram,tps`; `decode_txt` leaves malformed/missing at defaults and sets `proto=0` when absent. `to_json`/`from_json` follow the key list in kapitsa's `kKeys` plus `extra` pass-through (numbers clamped to `[-1, 1e7]`, integers within ±2^30, `since` in `[0, 1e11)`). `parse_cluster` rejects bodies over `kMaxClusterBody`, nesting over `kMaxClusterDepth` (use `json.loads` with `object_pairs_hook` depth counting), or non-objects. `precision_rank` as in kapitsa (`bf16/fp16/f16`=16, `*bit`=int, `q<N>*`=int, `fp8`=8, `fp4`=4, `*gb`=2, else 0). `pick_server` follows kapitsa's rank tuple: `(same_variant?0:1, same?0:-precision_rank, rtt>0?rtt:1e9, -tok_s)` over peers with `proto==1`, `whole`, no `routes_to`, `rtt>=0`, `host`, `port>0`, same `model_base`. `format_table` returns plain-text lines (no ANSI): header, this Mac's rows (by port) first, then others sorted by `(name.lower(), host, port)`; columns `Mac`, `Chip · RAM`, `Model`, `Runs`, `tok/s`, `Link`, trimmed to `width`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest dev.tests.server.test_cluster -v`
Expected: PASS (all cases)

- [ ] **Step 5: Commit**

```bash
git add server/cluster.py dev/tests/server/test_cluster.py
git commit -m "feat(cluster): peer record, /cluster JSON and server selection rules"
```

---

### Task 2: `GET /cluster` route on the server

**Files:**
- Modify: `server/server.py` (route table ~line 1013, `FrontendHandler`, `FrontendServer.__init__` and `status`)
- Modify: `dev/tests/server_fixtures.py` (`Harness.__init__`: add `private=False` kwarg, pass `private=private` to `api.FrontendServer`)
- Test: `dev/tests/server/test_cluster_routes.py`

**Interfaces:**
- Consumes: `cluster.PeerInfo`, `cluster.to_json` (Task 1); `FrontendServer` fields; `app.model` / `app.backend.is_ready()`; `diagnostics`.
- Produces:
  - `FrontendHandler._get_cluster(self)` — sends `200` with `cluster.to_json(self.server.cluster_info())`; `404` when the server is `--private`.
  - `FrontendServer.cluster_info(self) -> cluster.PeerInfo` — builds this server's record: `id` (server instance id or random hex), `name` (computer name via `socket.gethostname()` stripped of `.local`), `chip`/`ram_gb`/`budget_gb`/`free_gb` from status or defaults, `model` (`app.model` normalized), `whole` (`memory_plan` streamed parts are zero — see Step 3), `tok_s` (recent decode rate, 0 without), `version`, `port`, `host` (LAN address), `since` (server `started_at`), `routes_to` (`""` or the peer name when this server forwards).
  - Route `("GET", "/cluster"): Route(FrontendHandler._get_cluster, public=True)`.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_cluster_routes.py
import json
import unittest
from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase
from server import cluster


class ClusterRouteTests(HarnessTestCase):
    def test_get_cluster_describes_this_server(self):
        harness = self.harness()
        status, ctype, payload = harness.request("GET", "/cluster")
        self.assertEqual(status, 200)
        body = json.loads(payload)
        self.assertEqual(body["proto"], 1)
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["port"], harness.server.server_port)
        self.assertIn("id", body)
        self.assertTrue(body["whole"])

    def test_get_cluster_is_public_without_api_key(self):
        harness = self.harness(api_key="secret")
        status, _, payload = harness.request("GET", "/cluster")
        self.assertEqual(status, 200, payload)

    def test_private_server_does_not_answer_cluster(self):
        harness = self.harness(private=True)
        status, _, _ = harness.request("GET", "/cluster")
        self.assertEqual(status, 404)

    def test_status_reports_a_cluster_section(self):
        harness = self.harness()
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertIn("cluster", json.loads(payload))

    def test_cluster_parses_back_with_parse_cluster(self):
        harness = self.harness()
        _, _, payload = harness.request("GET", "/cluster")
        parsed = cluster.parse_cluster(payload)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.id, harness.server.instance_id)
```

Note: `FakeRuntime.status_event` is `native_peer.status_event()`, whose document has `streamed_experts: null` and `streamed_table: null` (no streaming) and `ready: true`, so `whole` is `True` for a default harness. A harness whose status has a non-null `streamed_experts` gets `whole: False` (add that case in Task 5 with a patched `status_event`).

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest dev.tests.server.test_cluster_routes -v`
Expected: FAIL — `404 not found` on `/cluster`, `KeyError: 'cluster'` in status.

- [ ] **Step 3: Implement the route and `cluster_info`**

Add `("GET", "/cluster"): Route(FrontendHandler._get_cluster, public=True)` beside `/health` in `ROUTES`. `_get_cluster` calls `self.server.cluster_info()` and `self.send_json(200, cluster.to_json(info))`; if the server was built with `private=True` (new `FrontendServer.__init__` kwarg defaulting to `False`, stored as `self.private`), raise `APIError(404, "not found", "not_found")`. `cluster_info()` reads `self.app.status()` for `memory_plan` and `metrics.decode_tokens_per_second` (0 when absent): `whole = not status.get("streamed_experts") and not status.get("streamed_table") and status.get("ready") is True`; `model = self.app.model`; `budget_gb`/`free_gb` from `memory_plan.device.physical_memory_bytes` / `memory_plan.budget` when present else 0; `name = socket.gethostname().removesuffix(".local")`; `host = self._host_address()` — a small helper returning `self.server_address[0]` when it is not loopback else `"127.0.0.1"` (Task 3 replaces it with `discovery.lan_address()`); `id = self.instance_id`; `since = self.started_at`; `version` from `importlib.metadata.version("splash")` fallback `""`. Add `status["cluster"] = {"private": self.private, "peer": cluster.to_json(self.cluster_info())}` in `FrontendServer.status()`. Pass `private` from `main()` (`args.private`; the `--private` parser flag is added in Task 5 — until then, default `False`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest dev.tests.server.test_cluster_routes -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add server/server.py dev/tests/server/test_cluster_routes.py
git commit -m "feat(cluster): GET /cluster and a cluster section in /status"
```

---

### Task 3: Discovery — advertise and browse with DNS-SD (`server/discovery.py`)

**Files:**
- Create: `server/discovery.py`
- Test: `dev/tests/server/test_discovery.py`

**Interfaces:**
- Consumes: `cluster` (Task 1), `cluster.PeerInfo`, `cluster.encode_txt`, `cluster.decode_txt`, `cluster.parse_cluster`.
- Produces:
  - `this_mac() -> cluster.PeerInfo` (name, chip via `sysctl -n machdep.cpu.brand_string`, `ram_gb` via `os.sysconf`, `link="this Mac"`).
  - `new_id() -> str` (16 random hex digits: `secrets.token_hex(8)`).
  - `lan_address() -> str` (default-route interface IPv4; `""` without network).
  - `link_to(ipv4: str) -> str` (`"this Mac"`, `"Wi-Fi"`, `"Ethernet"`, `"Thunderbolt"`, `"network"`).
  - `named_peers() -> list[str]` (from `SPLASH_PEERS` env, comma-separated, and `~/.splash/peers` one per line, `#` comments; `"host[:port]"`, port 8000 default).
  - `split_peer(addr: str) -> tuple[str, int]` (`"10.0.0.2"` → `("10.0.0.2", 8000)`; `"10.0.0.2:9000"` → `("10.0.0.2", 9000)`).
  - `add_peer(addr: str) -> None` (appends to `SPLASH_PEERS` for this process).
  - `class Advertiser` — `Advertiser(port: int, info: Callable[[], PeerInfo], service: str = SERVICE_TYPE)`, `error() -> str`, context manager (`__enter__`/`__exit__`); registers via `DNSServiceRegister` on a background thread.
  - `class Browser` — `Browser(service: str = SERVICE_TYPE, peers: Iterable[str] = ())`; `peers() -> list[PeerInfo]`, `wait(seconds: float)`, `changes() -> int`, `error() -> str`, `close() -> None`, context manager; browses via `DNSServiceBrowse`/`DNSServiceResolve`, reads each peer's `GET /cluster` and times `GET /health` (median of 3), refreshes every few seconds.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_discovery.py
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from server import cluster, discovery


class FakeClusterHandler(BaseHTTPRequestHandler):
    body = b"{}"
    health = b'{"status":"ok"}'
    def log_message(self, *a): pass
    def do_GET(self):
        data = self.health if self.path == "/health" else self.body
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class NamedPeerTests(unittest.TestCase):
    def test_named_peers_parses_env_and_file(self):
        with mock.patch.dict("os.environ", {"SPLASH_PEERS": "10.0.0.2,10.0.0.3:9000"}), \
             mock.patch.object(discovery, "_peers_file", return_value=None):
            self.assertEqual(discovery.named_peers(), ["10.0.0.2", "10.0.0.3:9000"])

    def test_peer_address_splits_host_and_default_port(self):
        self.assertEqual(discovery.split_peer("10.0.0.2"), ("10.0.0.2", 8000))
        self.assertEqual(discovery.split_peer("10.0.0.2:9000"), ("10.0.0.2", 9000))

    def test_add_peer_appends_to_the_environment(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            discovery.add_peer("10.0.0.9:8001")
            self.assertIn("10.0.0.9:8001", discovery.named_peers())


class BrowserTests(unittest.TestCase):
    def test_browser_reads_named_peer_cluster_and_health(self):
        m = cluster.PeerInfo(id="p1", name="Other", model="qwen3.8-27b:4bit",
                             whole=True, port=0, host="127.0.0.1")
        FakeClusterHandler.body = json.dumps(cluster.to_json(m)).encode()
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeClusterHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        b = discovery.Browser(peers=[f"127.0.0.1:{port}"])
        self.addCleanup(b.close)
        b.wait(1.0)
        peers = [p for p in b.peers() if p.id == "p1"]
        self.assertEqual(len(peers), 1)
        self.assertEqual(peers[0].port, port)
        self.assertGreaterEqual(peers[0].rtt_ms, 0)
        self.assertEqual(peers[0].link, "this Mac")

    def test_browser_reports_not_answering_peer(self):
        b = discovery.Browser(peers=["127.0.0.1:1"])
        self.addCleanup(b.close)
        b.wait(0.5)
        self.assertTrue(all(p.rtt_ms == -1 for p in b.peers()) or b.peers() == [])


class ThisMacTests(unittest.TestCase):
    def test_this_mac_names_the_machine_and_its_memory(self):
        m = discovery.this_mac()
        self.assertEqual(m.link, "this Mac")
        self.assertGreater(m.ram_gb, 0)
        self.assertTrue(m.name)

    def test_new_id_is_16_hex_digits(self):
        i = discovery.new_id()
        self.assertEqual(len(i), 16)
        int(i, 16)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest dev.tests.server.test_discovery -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'server.discovery'`

- [ ] **Step 3: Implement `server/discovery.py`**

Use `ctypes.CDLL(None)` (or `ctypes.CDLL("/usr/lib/libSystem.B.dylib")`) for `DNSServiceRegister`, `DNSServiceBrowse`, `DNSServiceResolve`, `DNSServiceGetAddrInfo`, `DNSServiceProcessResult`, `DNSServiceRefSockFD`, `TXTRecordCreate/SetValue/Deallocate`, `DNSServiceRefDeallocate`. Constants: `kDNSServiceFlagsShareConnection=0x40000000` if used, `kDNSServiceInterfaceIndexAny=0`, `kDNSServiceType_TXT=16`, `kDNSServiceErr_PolicyDenied=-65570`, `kDNSServiceErr_NoSuchRecord=-65554`. Mirror kapitsa `discovery.cpp`'s structure: `Advertiser` opens a `DNSServiceRegister` ref on `service` with a name = computer name and a TXT callback that re-encodes `cluster.encode_txt(info())` on its own thread (poll every ~2 s); `Browser` starts `DNSServiceBrowse` on a thread, on each `DNSServiceResolve` gets host/port, reads `GET http://host:port/cluster` (timeout 1 s, `http.client.HTTPConnection`), times `GET /health` (median of three) and sets `rtt_ms`, `host`, `port`, `link = link_to(host)`. Named peers from `named_peers()` are read the same way without Bonjour; a peer found both ways counts once (by `(host, port)`). `wait(seconds)` waits until `seconds` after start plus up to 1 s for found-but-unread peers. `link_to` shells `route -n get <ipv4>` (parse `interface:`) then maps interface prefix `en0`→"Wi-Fi", `en1`→"Ethernet", `bridge`/`thunderbolt`→"Thunderbolt", loopback→"this Mac", else "network"; keep it small and mockable (`_interface_for(ipv4)`). `lan_address()` shells `route -n get default` for the interface and `ipconfig getifaddr <iface>`. `this_mac()` reads chip via `subprocess` `sysctl -n machdep.cpu.brand_string`, RAM via `os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9`. Make all subprocess/ctypes calls go through module-level functions so tests can mock them.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest dev.tests.server.test_discovery -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add server/discovery.py dev/tests/server/test_discovery.py
git commit -m "feat(cluster): Bonjour advertisement and peer browsing"
```

---

### Task 4: Router — forward `/v1` requests to the peer (`server/router.py`)

**Files:**
- Create: `server/router.py`
- Test: `dev/tests/server/test_router.py`

**Interfaces:**
- Consumes: `cluster.pick_server`, `cluster.PeerInfo`, `discovery.Browser`, `errors.APIError`.
- Produces:
  - `class Router` — `Router(browser, model: str, runs_whole_here: bool)`; `peer() -> PeerInfo | None` (caches `last`); `away() -> str`; `forward(method, path, headers, body, *, on_headers, on_chunk, on_done)`; `cancel()`; `close()`.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/server/test_router.py
import http.client
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from server import cluster, router as router_mod
from server.errors import APIError


class PeerHandler(BaseHTTPRequestHandler):
    requests = []
    def log_message(self, *a): pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        PeerHandler.requests.append((self.command, self.path, dict(self.headers), body))
        if json.loads(body).get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: chunk1\n\n")
            self.wfile.flush()
            time.sleep(0.05)
            self.wfile.write(b"data: chunk2\n\n")
            return
        data = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start_peer():
    PeerHandler.requests.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), PeerHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


class FakeBrowser:
    def __init__(self, peers): self._peers = peers
    def peers(self): return list(self._peers)


def peer_for(port):
    return cluster.PeerInfo(id="p", name="Other", model="qwen3.8-27b:4bit",
                            whole=True, host="127.0.0.1", port=port, rtt_ms=1.0, link="this Mac")


class RouterTests(unittest.TestCase):
    def test_forwards_a_whole_reply_with_credentials(self):
        server, port = start_peer()
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        seen = {"body": b""}

        def on_chunk(chunk):
            seen["body"] += chunk

        r.forward("POST", "/v1/chat/completions",
                  {"Authorization": "Bearer k", "Content-Type": "application/json"},
                  b'{"model":"qwen3.8-27b:4bit","messages":[]}',
                  on_headers=lambda s, h: seen.update(status=s, headers=h),
                  on_chunk=on_chunk,
                  on_done=lambda err: seen.update(err=err))
        self.assertEqual(seen["status"], 200)
        self.assertEqual(seen["body"], b'{"ok":true}')
        self.assertIsNone(seen["err"])
        method, path, headers, body = PeerHandler.requests[-1]
        self.assertEqual(headers.get("Authorization"), "Bearer k")

    def test_forwards_a_stream_chunk_by_chunk(self):
        server, port = start_peer()
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        chunks = []
        done = threading.Event()
        r.forward("POST", "/v1/chat/completions", {"Content-Type": "application/json"},
                  b'{"stream":true}', on_headers=lambda s, h: None,
                  on_chunk=chunks.append, on_done=lambda e: done.set())
        self.assertTrue(done.wait(2))
        self.assertEqual(chunks, [b"data: chunk1\n\n", b"data: chunk2\n\n"])

    def test_no_peer_raises_503_with_api_error_shape(self):
        r = router_mod.Router(FakeBrowser([]), "qwen3.8-27b:4bit", False)
        with self.assertRaises(APIError) as ctx:
            r.forward("POST", "/v1/chat/completions", {}, b"{}",
                      on_headers=lambda s, h: None, on_chunk=lambda b: None,
                      on_done=lambda e: None)
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(ctx.exception.retry_after, 10)

    def test_away_message_names_the_model_and_what_to_do(self):
        r = router_mod.Router(FakeBrowser([]), "qwen3.8-27b:4bit", False)
        self.assertIn("qwen3.8-27b", r.away())
        self.assertIn("--local", r.away())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest dev.tests.server.test_router -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'server.router'`

- [ ] **Step 3: Implement `server/router.py`**

`Router.forward(method, path, headers, body, *, on_headers, on_chunk, on_done)`:
- `to = self.peer()`; if `None`: `raise APIError(503, self.away(), "server_error", retry_after=10)` (the dialect's error shape is applied by the caller's error path; `server.py` will map `APIError` through `self.errors.answer`).
- Open `http.client.HTTPConnection(to.host, to.port, timeout=3)`; copy headers except hop-by-hop (`Host`, `Content-Length`, `Transfer-Encoding`, `Connection`, `Keep-Alive`, `Upgrade`, `TE`, `Trailer`, `Proxy-Connection`, `Accept-Encoding`, `Remote-Addr`, `Remote-Port`, `Local-Addr`, `Local-Port` — the same skip list as kapitsa's `route.cpp`); keep `Authorization`/`x-api-key` and `Content-Type`.
- `conn.request(method, path, body=body, headers=up)`; `resp = conn.getresponse()`.
- If not `text/event-stream`: read the whole body (`resp.read()`), call `on_headers(resp.status, dict(resp.getheaders()))`, `on_chunk(body)`, `on_done(None)`. A connection error before headers: `raise APIError(503, f"{model_base} runs on {describe(to)}, which did not answer ...", "server_error", retry_after=10)`; an error mid-body: `on_done("cut short")` after `on_headers`.
- If streaming: call `on_headers` then loop `resp.read1(65536)` (fallback `read(65536)`) until `b""`, calling `on_chunk`; on `OSError`/`IncompleteRead` call `on_done(str(err))` else `on_done(None)`. Expose `cancel()` (closes `conn`) so the handler's disconnect path cancels the peer's generation (kapitsa's `Forward::cancel`).
- `peer()` reads `self.browser.peers()` and `cluster.pick_server(peers, self.model, self.runs_whole_here)`; caches the last chosen peer under a lock for `away()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest dev.tests.server.test_router -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add server/router.py dev/tests/server/test_router.py
git commit -m "feat(cluster): forward /v1 requests to a peer with streaming relay"
```

---

### Task 5: Wire routing into the server (`--private`, `--peer`, `--local`, `--cluster-route`)

**Files:**
- Modify: `server/server.py` (dispatch in `do_POST`/`do_GET`/`do_DELETE`, `main()` startup), `install/launcher.py` (`serve` parser: add the flags and pass them to the server via explicit argv in `_server`), `dev/tests/server_fixtures.py` (`Harness.__init__`: add `router=None` kwarg, set `self.server.router = router`)
- Test: `dev/tests/server/test_cluster_routes.py` (extend), `dev/tests/install/test_launcher_cluster.py`

**Interfaces:**
- Consumes: `Router` (Task 4), `discovery.Browser/Advertiser/named_peers/add_peer` (Task 3), `cluster` (Task 1).
- Produces:
  - Server flags: `--private` (bool), `--peer HOST[:PORT]` (append), `--local` (bool), `--cluster-route` (bool, env `SPLASH_CLUSTER_ROUTE=1`).
  - `FrontendServer.router: Router | None`, `FrontendServer.private: bool`.
  - `server._advertises(host: str, private: bool) -> bool` — `False` when `private` or `host` is loopback (`127.0.0.1`, `localhost`, `::1`) or `unix_socket.path(host) is not None`, else `True`.
  - In `FrontendHandler.do_POST`: when `self.server.router is not None` and the path starts with `/v1/` (not `/v1/memory/release`), call `self.server.router.forward(...)` and stream the result back with the peer's status, headers (`Content-Type`) and chunks; SSE chunks relayed as they arrive with a keepalive on idle. `do_GET`/`do_DELETE` likewise for `/v1/models`, `/v1/responses/{id}`.

- [ ] **Step 1: Write the failing tests**

```python
# dev/tests/install/test_launcher_cluster.py
import io
import unittest
from unittest import mock
from install import launcher


class ClusterFlagsTests(unittest.TestCase):
    def test_serve_takes_cluster_flags(self):
        args = launcher.parse_args(["serve", "--model", "owner/repo", "--private",
                                    "--peer", "10.0.0.2", "--peer", "10.0.0.3:9000",
                                    "--local", "--cluster-route"])
        self.assertTrue(args.private)
        self.assertEqual(args.peer, ["10.0.0.2", "10.0.0.3:9000"])
        self.assertTrue(args.local)
        self.assertTrue(args.cluster_route)

    def test_cluster_flags_default_off(self):
        args = launcher.parse_args(["serve", "--model", "owner/repo"])
        self.assertFalse(args.private)
        self.assertEqual(args.peer, [])
        self.assertFalse(args.local)
        self.assertFalse(args.cluster_route)

    def test_server_command_line_carries_cluster_flags(self):
        args = launcher.parse_args(["serve", "--model", "owner/repo", "--private",
                                    "--peer", "10.0.0.2"])
        command, _ = launcher._server(args, launcher.paths.ROOT, launcher.paths.RUNTIME / "r.json")
        self.assertIn("--private", command)
        self.assertIn("--peer=10.0.0.2", command)

    def test_cluster_subcommand_parses(self):
        args = launcher.parse_args(["cluster", "--json", "--peer", "10.0.0.2"])
        self.assertEqual(args.command, "cluster")
        self.assertTrue(args.json)
        self.assertEqual(args.peer, ["10.0.0.2"])

    def test_cluster_rejects_unknown_options(self):
        with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            launcher.parse_args(["cluster", "--bogus"])
```

```python
# add to dev/tests/server/test_cluster_routes.py
import http.client
import time
from unittest import mock

from server import router as router_mod


class _Fixed:
    def __init__(self, peers):
        self._p = peers
    def peers(self):
        return list(self._p)


class ClusterRoutingTests(HarnessTestCase):
    def test_forwarding_router_relays_to_a_peer(self):
        # A peer server (a Harness with FakeRuntime) and a front server whose
        # Router points at the peer's cluster record.
        peer = self.harness()
        _, _, payload = peer.request("GET", "/cluster")
        info = cluster.parse_cluster(payload)
        info.host, info.port = "127.0.0.1", peer.server.server_port
        info.rtt_ms = 0.5
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model", False))
        status, ctype, body = front.request("POST", "/v1/chat/completions",
                                            {"model": "test-model",
                                             "messages": [{"role": "user", "content": "hi"}],
                                             "temperature": 0})
        self.assertEqual(status, 200, body)
        self.assertIn(b"choices", body)

    def test_forwarding_router_answers_503_when_no_peer(self):
        front = self.harness(router=router_mod.Router(_Fixed([]), "test-model", False))
        status, _, body = front.request("POST", "/v1/chat/completions",
                                        {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 503)
        self.assertIn(b"test-model", body)

    def test_streaming_request_is_relayed_as_event_stream(self):
        peer = self.harness()
        _, _, payload = peer.request("GET", "/cluster")
        info = cluster.parse_cluster(payload)
        info.host, info.port = "127.0.0.1", peer.server.server_port
        info.rtt_ms = 0.5
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model", False))
        status, ctype, body = front.request("POST", "/v1/chat/completions",
                                            {"model": "test-model", "stream": True,
                                             "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, body)
        self.assertIn("text/event-stream", ctype)
        self.assertIn(b"data:", body)

    def test_streaming_disconnect_cancels_the_peer_request(self):
        peer = self.harness()
        _, _, payload = peer.request("GET", "/cluster")
        info = cluster.parse_cluster(payload)
        info.host, info.port = "127.0.0.1", peer.server.server_port
        info.rtt_ms = 0.5
        router = router_mod.Router(_Fixed([info]), "test-model", False)
        with mock.patch.object(router, "cancel", wraps=router.cancel) as cancel:
            front = self.harness(router=router)
            connection = http.client.HTTPConnection("127.0.0.1", front.server.server_port, timeout=3)
            connection.request("POST", "/v1/chat/completions",
                               json.dumps({"model": "test-model", "stream": True,
                                           "messages": [{"role": "user", "content": "hi"}]}),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            response.read(16)
            connection.close()
            deadline = time.monotonic() + 2
            while not cancel.called and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(cancel.called)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest dev.tests.install.test_launcher_cluster dev.tests.server.test_cluster_routes -v`
Expected: FAIL — unrecognized arguments `--private`, no `cluster` subcommand, `Harness` has no `router=` kwarg.

- [ ] **Step 3: Implement**

`install/launcher.py`: add to the `serve` parser (after `_add_port(groups["network"], ...)`): `groups["network"].add_argument("--private", action="store_true", help=...)`, `groups["network"].add_argument("--peer", action="append", default=[], metavar="HOST[:PORT]", help=...)`, `groups["network"].add_argument("--local", action="store_true", help=...)`, `groups["network"].add_argument("--cluster-route", action="store_true", help=...)`. In `_server()`, append `--private` when set and `--peer=<addr>` for each peer to the command (the server's parser must accept them: add them in `server/server.py`'s `parse_args` as server-only arguments, like `--serve-record`). Add the `cluster` subcommand parser with `--json`, `--watch`/`-w`, `--peer` (append); `main()` dispatches `args.command == "cluster"` to a new `run_cluster(args)` in `install/launcher.py` that uses `server.discovery` — but note the launcher must stay stdlib-only: import `discovery` lazily inside `run_cluster` (it runs after `.venv` exists, like `_ensure_runtime`). `run_cluster` builds `discovery.Browser(peers=args.peer)`, `wait(2)`, prints `cluster.format_table(here, peers, width)` or JSON (`{"this_mac": ..., "servers": [...]}`), and with `--watch` redraws every 2 s until Ctrl+C.

`server/server.py`: in `parse_args`, add `--private` (store_true), `--peer` (append, default []), `--local` (store_true), `--cluster-route` (store_true, default from `SPLASH_CLUSTER_ROUTE=1`). In `main()`, after `app`/`server` are built: `for p in args.peer: discovery.add_peer(p)`; decide `runs_whole_here = not args.local and not args.cluster_route and server.cluster_info().whole` (the engine's plan already loaded); if `_advertises(args.host, args.private)` create `Advertiser(args.port, server.cluster_info)`; if `not runs_whole_here` and not `args.private`, create `Router(Browser(peers=discovery.named_peers()), args.model, runs_whole_here)` and attach `server.router = router` (else `None`). In `FrontendHandler`, before `route.handler(...)` in `_dispatch` and before the generation path in `do_POST`, if `self.server.router` and the path is a forwardable `/v1/` route, relay through `router.forward` writing the peer's status and headers to the client (`self.send_response`, `Content-Type`, `Connection: close`), and on client disconnect call `router.cancel()`. Test `_advertises` directly in `dev/tests/server/test_cluster_routes.py`: `("127.0.0.1", False)`, `("localhost", False)`, `("unix:/tmp/s", False)`, `("0.0.0.0", True)`, `("192.168.1.5", True)`, `("0.0.0.0", True)` with `private=True` → `False`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest dev.tests.install.test_launcher_cluster dev.tests.server.test_cluster_routes -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add server/server.py install/launcher.py dev/tests/server/test_cluster_routes.py dev/tests/install/test_launcher_cluster.py
git commit -m "feat(cluster): --private/--peer/--local/--cluster-route and splash cluster"
```

---

### Task 6: Docs and final checks

**Files:**
- Modify: `docs/server.md` (new "Several Macs" section under "Network and authentication"), `docs/README.md` if a new doc is added (not needed).
- Test: none new; run the existing gates.

- [ ] **Step 1: Write the docs**

Add a `### Several Macs` subsection to `docs/server.md` after "Network and authentication": every `splash serve --host 0.0.0.0` registers `_splash._tcp` over Bonjour and answers `GET /cluster`; `splash cluster` lists peers (`--json`, `--watch`, `--peer`); `--private` hides a server; a Mac that would not hold the model whole forwards `/v1` to one that does (`--local` keeps it local); `--peer`/`SPLASH_PEERS`/`~/.splash/peers` for networks without Bonjour; macOS Local Network permission. Reference the real files (`server/cluster.py`, `server/discovery.py`, `server/router.py`) so `make architecture-check`'s prose-path rule passes.

- [ ] **Step 2: Run the gates**

Run: `.venv/bin/python -m unittest dev.tests.server.test_cluster dev.tests.server.test_discovery dev.tests.server.test_router dev.tests.server.test_cluster_routes dev.tests.install.test_launcher_cluster -v`
Expected: PASS
Run: `make architecture-check` (with `.venv` python; `PYTHON=.venv/bin/python`) — Expected: PASS
Run: `.venv/bin/python -m ruff check --config dev/ruff.toml server install dev` and `ruff format --check` — Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add docs/server.md
git commit -m "docs: Several Macs (cluster) section"
```

---

## Self-review notes

- Spec coverage: kapitsa's "Several Macs" has three parts — (1) discovery/`/cluster`/`splash cluster` (Tasks 1–3, 5), (2) request routing to a Mac that holds the model whole (Tasks 4–5), (3) layer-splitting `kapitsa stage`/`--split` (not in this plan; requires native layer-loop changes and is a separate plan). `--local`, `--private`, `--peer`/`SPLASH_PEERS`, `--cluster-route` are covered in Task 5. `--watch`/`--json` in Task 5. Not covered: pairing two Macs that each stream the same model (kapitsa's `pair.cpp`), which depends on the native split — explicitly deferred.
- Type consistency: `PeerInfo` field names used across Tasks 1–5 match Task 1's definition; `Router.forward(method, path, headers, body, *, on_headers, on_chunk, on_done)` is the signature both Task 4's tests and Task 5's server wiring use; `Browser.peers()` returns `list[PeerInfo]` as `Router.peer()` expects.
- Review Focus mapping: peer asleep/off-network → Task 4 `test_no_peer_raises_503_with_api_error_shape` + Task 5 `test_forwarding_router_answers_503_when_no_peer`; different model / malformed body → Task 1 `test_skips_not_whole_not_answering_other_model_and_proxies` and `test_parse_cluster_refuses_oversized_deep_and_non_json_bodies`; disconnect mid-stream → Task 5 `test_streaming_disconnect_cancels_the_peer_request`; two servers on one Mac → `pick_server` rank tuple + `format_table` ordering (Task 1); `--api-key` forwarding → Task 4 `test_forwards_a_whole_reply_with_credentials`; loopback `--host` never advertises → Task 5's loopback check (add `test_loopback_host_is_not_advertised` there: `main()` wiring sets `Advertiser` only when the host is non-loopback — assert via a mocked `discovery.Advertiser` in a `main()` test, or factor the decision into `_advertise(host, private)` returning a bool and test it directly).
