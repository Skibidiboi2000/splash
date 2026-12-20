"""Sending a /v1 request to the Mac that serves the model: picks the peer
cluster.pick_server names, relays its answer back (headers, body chunks),
and cancels the peer's generation when the client goes away.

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
import queue
import socket
import threading
import time

from . import cluster
from .errors import APIError

# The longest reaching the peer may take, the longest wait for its reply's
# headers, the longest a streaming reply may stay silent between chunks,
# and the longest a whole reply may take once its headers arrived.
CONNECT_SECONDS = 3.0
HEADER_WAIT_SECONDS = 600.0
STREAM_IDLE_SECONDS = 600.0
WHOLE_REPLY_SECONDS = 3600.0

# The seconds a client is invited to wait before retrying a refusal.
_RETRY_AFTER = 10

# The seconds a peer that failed a forward is passed over for, doubled per
# failure in a row and capped at the longest, so a peer that answers
# discovery but errors on every request is not paid a timeout per request.
_BACKOFF_SECONDS = 2.0
_BACKOFF_MAX_SECONDS = 30.0

# Request headers that belong to one connection, not to the request, and
# so are not passed on (the same skip list as kapitsa's route.cpp).
_HOP_BY_HOP = frozenset(
    {
        "host",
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


class Forward:
    """One forwarded request, from forward()'s start to its end: the
    connection to the peer, the client's cancel, and the worker's queue."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cancelled = False
        self.conn: http.client.HTTPConnection | None = None
        self.events: queue.Queue = queue.Queue()

    def cancelled_now(self) -> bool:
        with self.lock:
            return self.cancelled

    def attach(self, conn) -> bool:
        """Hold the peer connection for cancel(); False once cancelled."""
        with self.lock:
            if self.cancelled:
                return False
            self.conn = conn
            return True

    def detach(self):
        with self.lock:
            self.conn = None

    def cancel(self) -> None:
        """Mark the request cancelled and cut its exchange with the peer, if
        one is under way. Idempotent."""
        with self.lock:
            self.cancelled = True
            conn = self.conn
        if conn is None:
            return
        try:
            if conn.sock is not None:
                conn.sock.shutdown(socket.SHUT_RDWR)
        except (OSError, AttributeError):
            pass
        try:
            conn.close()
        except OSError:
            pass


class Router:
    """Forwards requests to a peer when this Mac does not run the model
    whole, and remembers the last peer it picked for its messages."""

    def __init__(self, browser, model: str, runs_whole_here: bool):
        self.browser = browser
        self.model = model
        self.runs_whole_here = bool(runs_whole_here)
        self._lock = threading.Lock()
        self._last: cluster.PeerInfo | None = None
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
        None once the router is closed or no peer qualifies now."""
        with self._lock:
            if self._closed:
                return None
        # A peer discovery marked not answering (rtt_ms < 0) is skipped by
        # pick_server; one whose forwards keep failing is skipped here until
        # its backoff ends.
        peers = [p for p in self.browser.peers() if not self._waiting(p)]
        p = cluster.pick_server(peers, self.model, self.runs_whole_here)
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

    def away(self) -> str:
        """Why no peer answers now, and what would change that."""
        last = self.last()
        model = cluster.model_base(self.model)
        if last is None:
            return (
                f"No Mac on this network serves {model} whole now. This server "
                "keeps looking and sends requests to one as soon as it appears; "
                "restarted with --local it runs the model on this Mac."
            )
        # A peer under backoff answered lately and failed: say so, not
        # "asleep", which would send its owner looking for a network problem.
        if self._waiting(last):
            why = "did not answer the last requests well and is being retried shortly"
        else:
            why = "does not answer now (asleep, stopped or off the network)"
        return (
            f"{model} runs on {cluster.describe(last)}, which {why}. This "
            "server keeps looking and sends requests there again once it "
            "answers; restarted with --local it runs the model on this Mac."
        )

    def _unanswered(self, to, reason) -> str:
        """The sentence for a request the peer did not answer."""
        return (
            f"{cluster.model_base(self.model)} runs on {cluster.describe(to)}, "
            f"which did not answer ({reason}). This server keeps looking and "
            "sends requests there again once it answers; restarted with --local "
            "it runs the model on this Mac."
        )

    def _shutting_down(self) -> APIError:
        return APIError(503, "server is shutting down", "server_shutdown")

    def _register(self) -> Forward | None:
        """A new request's state, held for close(); None once closed."""
        request = Forward()
        with self._lock:
            if self._closed:
                return None
            self._forwards.add(request)
        return request

    def _unregister(self, request: Forward) -> None:
        with self._lock:
            self._forwards.discard(request)

    def forward(
        self,
        method,
        path,
        headers,
        body,
        *,
        on_headers,
        on_chunk,
        on_done,
        on_idle=None,
    ) -> Forward:
        """Sends one request to the peer and relays its reply: on_headers
        once, on_chunk for each body piece, on_done once with None or why
        the reply ended early. on_idle, when given, runs while the peer is
        silent; if it raises OSError the client left and the peer's
        generation is cancelled. Raises APIError when no peer answers.
        Returns the request, which cancel() stops."""
        request = self._register()
        if request is None:
            raise self._shutting_down()
        # A close() after _register holds the request and cancels it; the
        # poll below reads that cancel as it reads the client's.
        if request.cancelled_now():
            self._unregister(request)
            raise self._shutting_down()
        try:
            to = self.peer()
            if to is None:
                raise APIError(
                    503, self.away(), "server_error", retry_after=_RETRY_AFTER
                )
            up = {}
            for name, value in headers.items():
                if name.lower() not in _HOP_BY_HOP:
                    up[name] = value
            worker = threading.Thread(
                target=self._exchange,
                args=(request, to, method, path, up, body),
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
                            if delivered:
                                on_done("cancelled")
                                return request
                            raise APIError(
                                503,
                                self._unanswered(to, "cancelled"),
                                "server_error",
                                retry_after=_RETRY_AFTER,
                            )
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
                        raise APIError(
                            503,
                            self._unanswered(to, event[1]),
                            "server_error",
                            retry_after=_RETRY_AFTER,
                        )
                    else:  # "done"
                        on_done(event[1])
                        return request
            finally:
                request.detach()
                worker.join(timeout=1.0)
        finally:
            # close() has a handle on the request until here, so its cancel
            # cannot miss the exchange.
            self._unregister(request)

    def _exchange(self, request, to, method, path, up, body) -> None:
        """The worker thread: one HTTP exchange with the peer, pushed onto
        request.events as ("headers", status, headers), ("body", chunk) and
        ("done", error_or_None), or ("error", exc) before any headers."""
        events = request.events
        conn = http.client.HTTPConnection(to.host, to.port, timeout=CONNECT_SECONDS)
        if not request.attach(conn):
            events.put(("done", "cancelled"))
            conn.close()
            return
        sent_headers = False
        try:
            # The connect timeout bounds only reaching the peer: once there,
            # the wait is for generation, which a non-streamed reply spends
            # before its headers and a streamed one before its first chunk.
            conn.connect()
            if conn.sock is not None:
                conn.sock.settimeout(HEADER_WAIT_SECONDS)
            conn.request(method, path, body=body, headers=up)
            resp = conn.getresponse()
            self._answered(to)
            ctype = (resp.getheader("Content-Type") or "").lower()
            events.put(("headers", resp.status, dict(resp.getheaders())))
            sent_headers = True
            if "text/event-stream" not in ctype:
                if conn.sock is not None:
                    conn.sock.settimeout(WHOLE_REPLY_SECONDS)
                events.put(("body", resp.read()))
                events.put(("done", None))
                return
            if conn.sock is not None:
                conn.sock.settimeout(STREAM_IDLE_SECONDS)
            read = getattr(resp, "read1", None) or resp.read
            try:
                while True:
                    chunk = read(65536)
                    if not chunk:
                        break
                    events.put(("body", chunk))
            except TimeoutError as exc:
                events.put(("done", f"cut short: {exc}"))
                return
            except OSError as exc:
                # The connection was closed under us: by cancel(), or by the
                # peer, which is a reply cut short.
                if request.cancelled_now():
                    events.put(("done", "cancelled"))
                else:
                    events.put(("done", f"cut short: {exc}"))
                return
            events.put(("done", None))
        except Exception as exc:
            if sent_headers:
                events.put(("done", f"cut short: {exc}"))
            else:
                # A cancelled exchange is the client's doing, not the peer's.
                if not request.cancelled_now():
                    self._failed(to)
                events.put(("error", exc))
        finally:
            try:
                conn.close()
            except OSError:
                pass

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

    def close(self) -> None:
        """Cancels every request in flight, refuses new ones, and stops the
        browser. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            forwards = list(self._forwards)
        for one in forwards:
            one.cancel()
        close = getattr(self.browser, "close", None)
        if close is not None:
            try:
                close()
            except AttributeError:
                pass
