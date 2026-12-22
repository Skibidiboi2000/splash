"""What a Mac in the cluster says about itself, and how the server picks
one to answer for it: the peer record the TXT and /cluster JSON carry, the
model name and precision rules selection compares, and the plain-text
table the /cluster page shows.

Standard library only.
"""

import json
import math
import re
from dataclasses import dataclass, field

# The Bonjour service type peers advertise under, and the record version
# this build speaks.
SERVICE_TYPE = "_splash._tcp"
PROTO = 1
# The most /cluster JSON is read from, and the deepest it may nest.
kMaxClusterBody = 64 << 10
kMaxClusterDepth = 8
# The largest number a peer's sizes and rates are read as; anything past
# it is a mistake, not a fact.
kMaxNum = 1e7


@dataclass
class PeerInfo:
    """One Mac as the cluster sees it: what its TXT record and /cluster
    JSON say, plus what the probe around it measured (rtt_ms, link) and
    whatever fields a later build adds (extra)."""

    proto: int = 1
    id: str = ""
    name: str = ""
    chip: str = ""
    ram_gb: float = 0.0
    budget_gb: float = 0.0
    free_gb: float = 0.0
    model: str = ""
    whole: bool = False
    tok_s: float = 0.0
    version: str = ""
    port: int = 0
    host: str = ""
    routes_to: str = ""
    since: float = 0.0
    stage_port: int = 0
    stage_of: str = ""
    rtt_ms: float = 0.0
    link: str = ""
    extra: dict = field(default_factory=dict)


def _fmt0(v):
    """A number as whole digits: positive and finite, capped at kMaxNum;
    anything else is 0."""
    return "%.0f" % (min(v, kMaxNum) if math.isfinite(v) and v > 0 else 0.0)


def _txt_str(s):
    """One length-prefixed TXT string, cut to 255 bytes on a character
    boundary."""
    data = s.encode("utf-8")
    if len(data) > 255:
        data = data[:255].decode("utf-8", "ignore").encode("utf-8")
    return bytes((len(data),)) + data


def encode_txt(m):
    """The TXT record a peer advertises: proto, id, model, whole, ram and
    tps as length-prefixed key=value strings."""
    fields = (
        ("proto", str(m.proto)),
        ("id", m.id),
        ("model", m.model),
        ("whole", "1" if m.whole else "0"),
        ("ram", _fmt0(m.ram_gb)),
        ("tps", _fmt0(m.tok_s)),
    )
    return b"".join(_txt_str(k + "=" + v) for k, v in fields)


def _txt_num(v):
    """A TXT value as a number, or None for one that is malformed,
    negative, infinite or past kMaxNum."""
    try:
        x = float(v)
    except ValueError:
        return None
    if not math.isfinite(x) or x < 0 or x > kMaxNum:
        return None
    return x


def decode_txt(data):
    """The peer record in a TXT record. A record without proto is not a
    Splash server, so it comes back with proto 0; malformed strings and
    values are skipped."""
    m = PeerInfo()
    m.proto = 0
    i = 0
    while i < len(data):
        n = data[i]
        i += 1
        if i + n > len(data):
            break
        s = data[i : i + n].decode("utf-8", "replace")
        i += n
        k, sep, v = s.partition("=")
        if not sep:
            continue
        if k == "proto":
            x = _txt_num(v)
            m.proto = int(x) if x is not None else 0
        elif k == "id":
            m.id = v
        elif k == "model":
            m.model = v
        elif k == "whole":
            m.whole = v == "1"
        elif k == "ram":
            m.ram_gb = _txt_num(v) or 0.0
        elif k == "tps":
            m.tok_s = _txt_num(v) or 0.0
    return m


# The keys /cluster JSON carries, in the order it writes them.
_JSON_KEYS = (
    "proto",
    "id",
    "name",
    "chip",
    "ram_gb",
    "budget_gb",
    "free_gb",
    "model",
    "whole",
    "tok_s",
    "version",
    "port",
    "host",
    "routes_to",
    "since",
    "stage_port",
    "stage_of",
    "rtt_ms",
    "link",
)
_JSON_NUMBERS = ("ram_gb", "budget_gb", "free_gb", "tok_s", "rtt_ms")
_JSON_STRINGS = (
    "id",
    "name",
    "chip",
    "model",
    "version",
    "host",
    "routes_to",
    "stage_of",
    "link",
)


def to_json(m):
    """A peer record as the dict /cluster serves: every known field, then
    any extra fields verbatim."""
    j = {k: getattr(m, k) for k in _JSON_KEYS}
    if isinstance(m.extra, dict):
        for k, v in m.extra.items():
            if k not in j:
                j[k] = v
    return j


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _in_range(v, lo, hi, hi_open=False):
    """Whether a JSON number, never a bool, is finite and within [lo, hi]
    (or [lo, hi)). An int is compared as an int, so an arbitrarily long one
    cannot overflow the way a conversion to float would."""
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return lo <= v < hi if hi_open else lo <= v <= hi
    if not isinstance(v, float) or not math.isfinite(v):
        return False
    return lo <= v < hi if hi_open else lo <= v <= hi


def from_json(j):
    """The peer record in /cluster JSON. Anything mistyped, out of range
    or missing stays at its default; keys this build does not know go to
    extra."""
    m = PeerInfo()
    m.proto = 0
    if not isinstance(j, dict):
        return m
    for k, v in j.items():
        if k == "proto":
            m.proto = v if _is_int(v) and -(1 << 30) < v < (1 << 30) else 0
        elif k in ("port", "stage_port"):
            setattr(m, k, v if _is_int(v) and 0 <= v <= 65535 else 0)
        elif k in _JSON_NUMBERS:
            if _in_range(v, -1, kMaxNum):
                setattr(m, k, float(v))
        elif k == "since":
            if _in_range(v, 0, 1e11, hi_open=True):
                m.since = float(v)
        elif k == "whole":
            if isinstance(v, bool):
                m.whole = v
        elif k in _JSON_STRINGS:
            if isinstance(v, str):
                setattr(m, k, v)
        else:
            m.extra[k] = v
    return m


def _depth(v):
    """How deeply a parsed JSON value nests, counted without recursion."""
    depth = 0
    stack = [(v, 1)]
    while stack:
        node, d = stack.pop()
        if not isinstance(node, (dict, list)):
            continue
        depth = max(depth, d)
        children = node.values() if isinstance(node, dict) else node
        for child in children:
            stack.append((child, d + 1))
    return depth


def parse_cluster(body):
    """The peer record in a /cluster response body, or None when the body
    is oversized, not UTF-8, not JSON, nests too deep or is not an
    object."""
    if len(body) > kMaxClusterBody:
        return None
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return None
    try:
        j = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if _depth(j) > kMaxClusterDepth or not isinstance(j, dict):
        return None
    return from_json(j)


def model_base(model):
    """A model ID without its variant: what two Macs must share to serve
    the same model."""
    return model.lower().split(":", 1)[0]


def model_variant(model):
    """A model ID's variant after the first colon, lowercased, or ""."""
    parts = model.lower().split(":", 1)
    return parts[1] if len(parts) > 1 else ""


_DIGITS = re.compile(r"^(\d+)")


def precision_rank(variant):
    """A rough bit width for a variant name, higher more precise: bf16,
    fp16 and f16 count 16, Nbit counts N, qN counts N, fp8 and fp4 count
    8 and 4, and a *gb variant counts 2. An unknown name counts 0."""
    v = variant.lower()
    if v in ("bf16", "fp16", "f16"):
        return 16
    if v.endswith("bit"):
        match = _DIGITS.match(v)
        return int(match.group(1)) if match else 0
    if v.startswith("q") and len(v) > 1 and v[1].isdigit():
        match = _DIGITS.match(v[1:])
        return int(match.group(1)) if match else 0
    if "fp8" in v:
        return 8
    if "fp4" in v:
        return 4
    if v.endswith("gb"):
        return 2
    return 0


def pick_server(peers, model, runs_whole_here):
    """The peer to route a request to: the one already serving the same
    variant, else the most precise variant, then the lowest round trip
    and the fastest. None when this Mac runs the model whole itself, no
    model is named, or no peer qualifies."""
    if runs_whole_here or not model:
        return None
    base = model_base(model)
    variant = model_variant(model)
    best = None
    best_key = None
    for p in peers:
        if not (
            p.proto == PROTO
            and p.whole
            and not p.routes_to
            and not p.stage_port
            and p.rtt_ms >= 0
            and p.host
            and p.port > 0
            and model_base(p.model) == base
        ):
            continue
        same = model_variant(p.model) == variant
        key = (
            0 if same else 1,
            0 if same else -precision_rank(model_variant(p.model)),
            p.rtt_ms if p.rtt_ms > 0 else 1e9,
            -p.tok_s,
        )
        if best_key is None or key < best_key:
            best, best_key = p, key
    return best


def pick_pair(peers, model, max_rtt_ms=15.0):
    """The peer a Mac streaming `model` pairs with: one that streams the same
    model, answers, and is within the round trip (Thunderbolt). The earliest
    started wins (`since`, then id). None when no peer qualifies."""
    if not model:
        return None
    base = model_base(model)
    best = None
    best_key = None
    for p in peers:
        if not (
            p.proto == PROTO
            and not p.whole
            and not p.routes_to
            and not p.stage_port
            and p.rtt_ms > 0
            and p.rtt_ms <= max_rtt_ms
            and p.host
            and p.port > 0
            and model_base(p.model) == base
        ):
            continue
        key = (p.since if p.since > 0 else 1e18, p.id)
        if best_key is None or key < best_key:
            best, best_key = p, key
    return best


def pick_head_for_stage(peers, model, max_rtt_ms=15.0):
    """The peer a stage pairs with: the earliest peer that runs `model` alone
    (streams it, routes nothing) within the round trip. None when no peer
    qualifies."""
    if not model:
        return None
    base = model_base(model)
    best = None
    best_key = None
    for p in peers:
        if not (
            p.proto == PROTO
            and not p.whole
            and not p.routes_to
            and not p.stage_port
            and p.rtt_ms > 0
            and p.rtt_ms <= max_rtt_ms
            and p.host
            and p.port > 0
            and model_base(p.model) == base
        ):
            continue
        key = (p.since if p.since > 0 else 1e18, p.id)
        if best_key is None or key < best_key:
            best, best_key = p, key
    return best


def _chip_short(chip):
    return chip[len("Apple ") :] if chip.startswith("Apple ") else chip


def _chip_ram(m):
    """The Chip · RAM column: the chip, then its RAM when known."""
    chip = _chip_short(m.chip)
    ram = _fmt0(m.ram_gb) + " GB" if m.ram_gb > 0 else ""
    if chip and ram:
        return chip + " · " + ram
    return chip or ram


def describe(m):
    """A peer in words: its name (or host, or "a Mac"), then chip and RAM
    when known."""
    s = m.name or m.host or "a Mac"
    what = _chip_short(m.chip)
    if m.ram_gb > 0:
        ram = _fmt0(m.ram_gb) + " GB"
        what = what + ", " + ram if what else ram
    return s if not what else f"{s} ({what})"


def link_text(m):
    """The Link column: not answering, this Mac, or the link with its
    round trip when measured."""
    if m.rtt_ms < 0:
        return "not answering"
    if m.link == "this Mac":
        return "this Mac"
    s = m.link or "network"
    if m.rtt_ms > 0:
        s += " <1 ms" if m.rtt_ms < 1 else " " + _fmt0(m.rtt_ms) + " ms"
    return s


def how_it_runs(m):
    """The Runs column: stage, proxy, or how this Mac serves the model."""
    if m.stage_port > 0:
        return "stage"
    if m.routes_to:
        return "proxy"
    if not m.model:
        return ""
    if m.whole:
        return "in memory"
    return "streams from SSD"


_HEADER = ("Mac", "Chip · RAM", "Model", "Runs", "tok/s", "Link")


def _widths(rows, width):
    """The column widths that fit `width`: the widest cell each column
    holds, shrunk in a fixed order and then grown back when room is left.
    Returns the widths with the Chip column's 0 when it is dropped."""
    full = [
        max(3, len(_HEADER[0]), *(len(r[0]) for r in rows)),
        max(10, len(_HEADER[1]), *(len(r[1]) for r in rows)),
        max(5, len(_HEADER[2]), *(len(r[2]) for r in rows)),
        max(4, len(_HEADER[3]), *(len(r[3]) for r in rows)),
        max(5, len(_HEADER[4]), *(len(r[4]) for r in rows)),
        max(4, len(_HEADER[5]), *(len(r[5]) for r in rows)),
    ]
    wm, wc, wo, wr, wt, wl = full
    chip = True

    def total():
        widths = [wm, wc, wo, wr, wt, wl] if chip else [wm, wo, wr, wt, wl]
        return 4 + sum(widths) + 3 * (len(widths) - 1)

    while total() > width:
        if wr > 16:
            wr -= 1
        elif wm > 14:
            wm -= 1
        elif chip:
            chip = False
        elif wm > 10:
            wm -= 1
        elif wr > 9:
            wr -= 1
        elif wo > 14:
            wo -= 1
        else:
            break
    while total() < width and wm < full[0]:
        wm += 1
    while total() < width and wr < full[3]:
        wr += 1
    return [wm, wc if chip else 0, wo, wr, wt, wl]


def format_table(here, servers, width):
    """The /cluster table as plain-text lines: a header, then this Mac's
    rows first (by port), then the rest by name, host and port. Columns
    are clipped to `width`."""
    local = sorted((m for m in servers if m.link == "this Mac"), key=lambda m: m.port)
    rest = sorted(
        (m for m in servers if m.link != "this Mac"),
        key=lambda m: (m.name.lower(), m.host, m.port),
    )
    rows = []
    if not local:
        rows.append(
            (
                here.name or "this Mac",
                _chip_ram(here),
                "not serving",
                "",
                "–",
                "this Mac",
                True,
            )
        )
    for m in local + rest:
        runs = how_it_runs(m)
        if m.routes_to:
            runs += " → " + m.routes_to
        rows.append(
            (
                m.name or m.host,
                _chip_ram(m),
                m.model or "idle",
                runs,
                _fmt0(m.tok_s) if m.tok_s > 0 else "–",
                link_text(m),
                m.link == "this Mac",
            )
        )
    wm, wc, wo, wr, wt, wl = _widths(rows, width)
    lines = []

    def line(mark, cells):
        s = "  " + mark + " " + "   ".join(cells)
        lines.append(s.rstrip()[:width])

    def cells(mac, chip, model, runs, tps, link):
        out = [mac[:wm].ljust(wm)]
        if wc:
            out.append(chip[:wc].ljust(wc))
        out += [
            model[:wo].ljust(wo),
            runs[:wr].ljust(wr),
            tps[:wt].rjust(wt),
            link[:wl].ljust(wl),
        ]
        return out

    line(" ", cells(*_HEADER))
    for mac, chip, model, runs, tps, link, is_local in rows:
        line("*" if is_local else " ", cells(mac, chip, model, runs, tps, link))
    return lines
