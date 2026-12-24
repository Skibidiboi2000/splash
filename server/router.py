"""Sending a /v1 request to the Mac that serves the model (--cluster-route):
picks the peer cluster.pick_server names, relays its answer back (headers, body
chunks), and cancels the peer's generation when the client goes away. While no
peer answers, or the one asked refuses (PeerFailed), the server serves the
request itself.

The HTTP exchange runs on a worker thread so this thread can keep polling
for the client's departure while the peer is silent. The router serves many
clients at once, one connection worker each, so everything about one
request -- its connection, its cancelled flag, its queue -- belongs to the
forward() call that runs it, not to the router; cancel(handle) stops one
request, and close() stops them all.

Standard library only.
"""

from __future__ import annotations

import http.client
import math
import queue
import socket
import threading
import time

from . import cluster, json_codec
from .errors import QUARANTINED, APIError

# The longest reaching the peer may take, the longest a streaming reply may stay
# silent between chunks, and the longest a whole reply, or a reply's headers, may
# take.
CONNECT_SECONDS = 3.0
STREAM_IDLE_SECONDS = 600.0
WHOLE_REPLY_SECONDS = 3600.0
# The most bytes of a whole reply, which the relay holds until it is whole, and
# the pieces of a reply that may wait for a slow client.
WHOLE_REPLY_BYTES = 256 << 20
_WAITING_PIECES = 64

# The seconds a peer that failed a forward is passed over for, doubled per
# failure in a row and capped at the longest, so a peer that answers
# discovery but errors on every request is not paid a timeout per request.
_BACKOFF_SECONDS = 2.0
_BACKOFF_MAX_SECONDS = 30.0

# Request headers that belong to one connection, not to the request, or that
# this server checked itself (origin), and so are not passed on.
_HOP_BY_HOP = frozenset(
    {
        "host",
        "origin",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "upgrade",
        "te",
        "trailer",
        "proxy-connection",
        "accept-encoding",
        "remote-addr",
        "remote_addr",
        "remote-port",
        "remote_port",
        "local-addr",
        "local_addr",
        "local-port",
        "local_port",
    }
)


# Headers that carry a client's credentials for this server.
_CREDENTIALS = frozenset({"authorization", "x-api-key", "cookie"})


# The socket options that find a Mac which lost its power or network, 60 s after
# its last data.
KEEPALIVE_OPTIONS = (
    (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    (socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 30),
    (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10),
    (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3),
)

# Refusals that a peer gives every request: another API key, a Host it does not
# take, a split's stage. Every 5xx counts too, but the 504 of a request that ran
# out of the time the peer gives one.
_FAULTS = frozenset({401, 403, 421})
_TIMED_OUT = 504
# How a reply this server ended is told (on_done): it ran out of the request's
# time, or the server stops.
TIMED_OUT = "request timed out"
SHUTTING_DOWN = "server is shutting down"
# The most a refusal is read of. One of a request that stopped the peer's engine
# is relayed: it must not stop this one's.
_REFUSAL_BYTES = 65536


class PeerFailed(Exception):
    """A peer that did not serve a request, of whose answer nothing was relayed:
    this server serves it, or refuses it in its own words. `fault` tells a
    peer's failure from its refusal of this one request, which a longer context
    or a stored response here may serve."""

    def __init__(self, message, fault):
        super().__init__(message)
        self.fault = fault


class _Refused(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.fault = status in _FAULTS or (status >= 500 and status != _TIMED_OUT)


def _reason(error):
    """An exchange's failure in words that reach a terminal and a log: a
    malformed reply's hold the peer's bytes."""
    text = str(error)
    return text if text and text.isprintable() else type(error).__name__


def _asking_for(model, body, names):
    """A request's `body` asking for `model`, the name its peer serves, in
    place of one of this server's `names`."""
    try:
        fields = json_codec.loads(bytes(body).decode())
    except ValueError:
        return body
    if not isinstance(fields, dict) or fields.get("model") not in names:
        return body
    return json_codec.encode({**fields, "model": model})


class Forward:
    """One forwarded request, from forward()'s start to its end: its socket
    to the peer, the client's cancel, and the worker's queue."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cancelled = False
        self.sock: socket.socket | None = None
        self.events: queue.Queue = queue.Queue(_WAITING_PIECES)

    def cancelled_now(self) -> bool:
        with self.lock:
            return self.cancelled

    def attach(self, sock) -> bool:
        """Hold the socket to the peer for cancel(), which http.client lets
        go of as it reads a reply that ends with its connection; False once
        cancelled."""
        with self.lock:
            if self.cancelled:
                return False
            self.sock = sock
            return True

    def put(self, *event) -> None:
        """Hand the relay an event; dropped once the request is cancelled,
        whose relay reads no more."""
        while not self.cancelled_now():
            try:
                return self.events.put(event, timeout=0.5)
            except queue.Full:
                continue

    def cancel(self) -> None:
        """Mark the request cancelled and cut its exchange with the peer, if
        one is under way. Idempotent."""
        with self.lock:
            self.cancelled = True
            sock, self.sock = self.sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Router:
    """Forwards requests to a peer that runs the model whole, and remembers
    the last peer it picked for its messages."""

    def __init__(self, browser, model: str):
        self.browser = browser
        self.model = model
        self._lock = threading.Lock()
        # Told as each forward ends.
        self._ended = threading.Condition(self._lock)
        self._last: cluster.PeerInfo | None = None
        self._draining = False
        self._closed = False
        self._forwards: set[Forward] = set()
        # (host, port) -> (failures in a row, seconds to skip it until).
        self._backoff: dict[tuple[str, int], tuple[int, float]] = {}

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def peer(self) -> cluster.PeerInfo | None:
        """The peer to send the next request to, cached as the last one;
        None once the router drains or is closed, or no peer qualifies now."""
        with self._lock:
            if self._closed or self._draining:
                return None
        # A peer discovery marked not answering (rtt_ms < 0) is skipped by
        # pick_server; one whose forwards keep failing is skipped here until
        # its backoff ends.
        peers = [p for p in self.browser.peers() if not self._waiting(p)]
        p = cluster.pick_server(peers, self.model)
        if p is not None:
            with self._lock:
                self._last = p
        return p

    def _waiting(self, p: cluster.PeerInfo) -> bool:
        """Whether a forward to this peer is being passed over still."""
        with self._lock:
            record = self._backoff.get((p.host, p.port))
        return record is not None and time.monotonic() < record[1]

    def _failed(self, p: cluster.PeerInfo) -> None:
        """Counts a failed forward to a peer, which waits longer each time."""
        with self._lock:
            failures = self._backoff.get((p.host, p.port), (0, 0.0))[0] + 1
            # The exponent is capped too, so a peer failing forever stays a float.
            wait = min(
                _BACKOFF_SECONDS * 2.0 ** min(failures - 1, 16), _BACKOFF_MAX_SECONDS
            )
            self._backoff[(p.host, p.port)] = (failures, time.monotonic() + wait)

    def _answered(self, p: cluster.PeerInfo) -> None:
        """Clears a peer's failures: its headers arrived."""
        with self._lock:
            self._backoff.pop((p.host, p.port), None)

    def last(self) -> cluster.PeerInfo | None:
        """The peer picked last, or None."""
        with self._lock:
            return self._last

    def _shutting_down(self) -> APIError:
        return APIError(503, SHUTTING_DOWN, "server_shutdown")

    def _register(self) -> Forward | None:
        """A new request's state, held for close(); None once drained or
        closed."""
        request = Forward()
        with self._lock:
            if self._closed or self._draining:
                return None
            self._forwards.add(request)
        return request

    def _unregister(self, request: Forward) -> None:
        with self._ended:
            self._forwards.discard(request)
            self._ended.notify_all()

    def forward(
        self,
        method,
        path,
        headers,
        body,
        *,
        to,
        names=(),
        deadline=math.inf,
        on_headers,
        on_chunk,
        on_done,
        on_idle=None,
    ) -> Forward:
        """Sends one request to the peer `to`, which `names` name here, and
        relays its reply: on_headers once, on_chunk for each body piece, on_done
        once with None or why the reply ended early. on_idle, when given, runs
        while the peer is silent; if it raises OSError the client left and the
        peer's generation is cancelled. Raises PeerFailed when the peer does not
        serve it, and APIError when its reply has not begun by `deadline`
        (time.monotonic) or this router closes. Returns the request, which
        cancel() stops."""
        request = self._register()
        if request is None:
            raise self._shutting_down()
        # A close() after _register holds the request and cancels it; the
        # poll below reads that cancel as it reads the client's.
        if request.cancelled_now():
            self._unregister(request)
            raise self._shutting_down()
        try:
            # A client's credentials go to a peer this Mac's user named alone:
            # any host may say over Bonjour that it serves the model.
            dropped = _HOP_BY_HOP if to.named else _HOP_BY_HOP | _CREDENTIALS
            up = {k: v for k, v in headers.items() if k.lower() not in dropped}
            if body:
                body = _asking_for(to.model, body, names)
            worker = threading.Thread(
                target=self._exchange,
                args=(request, to, method, path, up, body, deadline),
                name="splash-forward",
                daemon=True,
            )
            worker.start()
            delivered = False
            try:
                while True:
                    try:
                        event = request.events.get(timeout=0.1)
                    except queue.Empty:
                        if request.cancelled_now():
                            # Cut by this router's close(), not by its client.
                            if not delivered:
                                raise self._shutting_down()
                            on_done(SHUTTING_DOWN)
                            return request
                        # A peer may send a byte of its reply at a time.
                        if time.monotonic() >= deadline:
                            request.cancel()
                            if not delivered:
                                raise APIError(504, TIMED_OUT, "request_timeout")
                            on_done(TIMED_OUT)
                            return request
                        if on_idle is not None:
                            try:
                                on_idle()
                            except OSError:
                                # The client left: stop the peer's generation.
                                request.cancel()
                                if delivered:
                                    on_done("cancelled")
                                return request
                        continue
                    kind = event[0]
                    if kind == "headers":
                        try:
                            on_headers(event[1], event[2])
                        except Exception:
                            request.cancel()
                            raise
                        delivered = True
                    elif kind == "body":
                        try:
                            on_chunk(event[1])
                        except Exception:
                            request.cancel()
                            raise
                    elif kind == "error":
                        request.cancel()
                        raise PeerFailed(
                            f"{cluster.describe(to)} did not serve a request "
                            f"({event[1]})",
                            event[2],
                        )
                    elif kind == "timeout":
                        request.cancel()
                        raise APIError(504, TIMED_OUT, "request_timeout")
                    else:  # "done"
                        on_done(event[1])
                        return request
            finally:
                worker.join(timeout=1.0)
        finally:
            # close() has a handle on the request until here, so its cancel
            # cannot miss the exchange.
            self._unregister(request)

    def _exchange(self, request, to, method, path, up, body, deadline) -> None:
        """The worker thread: one HTTP exchange with the peer, pushed onto
        request.events as ("headers", status, headers), ("body", chunk) and
        ("done", error_or_None), or before any headers ("error", why, whether
        it is the peer's failure) or ("timeout",)."""
        conn = http.client.HTTPConnection(to.host, to.port, timeout=CONNECT_SECONDS)
        sent_headers = False
        try:
            # The connect timeout bounds only reaching the peer: once there,
            # the wait is for generation, which a non-streamed reply spends
            # before its headers and a streamed one before its first chunk.
            conn.connect()
            sock = conn.sock
            if not request.attach(sock):
                return
            for level, option, value in KEEPALIVE_OPTIONS:
                sock.setsockopt(level, option, value)
            left = deadline - time.monotonic()
            sock.settimeout(max(min(left, WHOLE_REPLY_SECONDS), 0.01))
            conn.request(method, path, body=body, headers=up)
            resp = conn.getresponse()
            refusal = resp.read(_REFUSAL_BYTES) if resp.status >= 400 else b""
            if resp.status >= 400 and QUARANTINED.encode() not in refusal:
                raise _Refused(resp.status)
            self._answered(to)
            request.put("headers", resp.status, dict(resp.getheaders()))
            if refusal:
                request.put("body", refusal)
            sent_headers = True
            ctype = (resp.getheader("Content-Type") or "").lower()
            streamed = "text/event-stream" in ctype
            ends = time.monotonic() + WHOLE_REPLY_SECONDS
            held = 0
            # http.client closes a whole reply, and its socket, at its last byte.
            while not resp.isclosed():
                left = min(deadline, math.inf if streamed else ends) - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                sock.settimeout(min(left, STREAM_IDLE_SECONDS) if streamed else left)
                chunk = resp.read1(65536)
                if not chunk:
                    break
                held += len(chunk)
                if not streamed and held > WHOLE_REPLY_BYTES:
                    raise OSError("a reply larger than the relay holds")
                request.put("body", chunk)
            if resp.length:
                raise OSError("the reply ended early")
            request.put("done", None)
        except Exception as exc:
            # The wait's own end; a dead connection's timeout has an errno.
            waited = isinstance(exc, TimeoutError) and exc.errno is None
            if waited and conn.sock is None and not sent_headers:
                waited = False  # it was not reached
            overdue = waited and time.monotonic() >= deadline
            if sent_headers:
                request.put(
                    "done",
                    "request timed out" if overdue else f"cut short: {_reason(exc)}",
                )
            elif overdue:
                request.put("timeout")
            else:
                fault = getattr(exc, "fault", True)
                # A cancelled exchange is the client's doing, not the peer's.
                if fault and not request.cancelled_now():
                    self._failed(to)
                request.put("error", _reason(exc), fault)
        finally:
            conn.close()

    def cancel(self, request: Forward | None = None) -> None:
        """Stops a request in flight, by closing its connection to the peer;
        with none named, every request this router forwards. Safe from any
        thread; idempotent."""
        if request is not None:
            request.cancel()
            return
        with self._lock:
            forwards = list(self._forwards)
        for one in forwards:
            one.cancel()

    def drain(self, seconds) -> int:
        """Sends no request on from now, and waits up to `seconds` for those
        under way. Returns how many still are."""
        with self._ended:
            self._draining = True
            self._ended.wait_for(lambda: not self._forwards, seconds)
            return len(self._forwards)

    def close(self) -> None:
        """Cancels every request in flight, whose clients are told, refuses new
        ones, and stops the browser. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            forwards = list(self._forwards)
        for one in forwards:
            one.cancel()
        self.drain(1.0)
        close = getattr(self.browser, "close", None)
        if close is not None:
            try:
                close()
            except AttributeError:
                pass
