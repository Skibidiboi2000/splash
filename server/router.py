"""Sending a /v1 request to the Mac that serves the model: picks the peer
cluster.pick_server names, relays its answer back (headers, body chunks),
and cancels the peer's generation when the client goes away.

The HTTP exchange runs on a worker thread so this thread can keep polling
for the client's departure while the peer is silent.

Standard library only.
"""

from __future__ import annotations

import http.client
import queue
import socket
import threading

from . import cluster
from .errors import APIError

# The longest a streaming reply may stay silent between chunks, and the
# longest a whole reply may take once its headers arrived.
STREAM_IDLE_SECONDS = 600.0
WHOLE_REPLY_SECONDS = 3600.0

# The seconds a client is invited to wait before retrying a refusal.
_RETRY_AFTER = 10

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


class Router:
    """Forwards requests to a peer when this Mac does not run the model
    whole, and remembers the last peer it picked for its messages."""

    def __init__(self, browser, model: str, runs_whole_here: bool):
        self.browser = browser
        self.model = model
        self.runs_whole_here = bool(runs_whole_here)
        self._lock = threading.Lock()
        self._last: cluster.PeerInfo | None = None
        self._conn: http.client.HTTPConnection | None = None
        self._cancelled = False
        self._closed = False

    def peer(self) -> cluster.PeerInfo | None:
        """The peer to send the next request to, cached as the last one."""
        peers = list(self.browser.peers())
        p = cluster.pick_server(peers, self.model, self.runs_whole_here)
        if p is not None:
            with self._lock:
                self._last = p
        return p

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
        return (
            f"{model} runs on {cluster.describe(last)}, which does not answer now "
            "(asleep, stopped or off the network). This server keeps looking "
            "and sends requests there again once it is back; restarted with "
            "--local it runs the model on this Mac."
        )

    def _unanswered(self, to, reason) -> str:
        """The sentence for a request the peer did not answer."""
        return (
            f"{cluster.model_base(self.model)} runs on {cluster.describe(to)}, "
            f"which did not answer ({reason}). This server keeps looking and "
            "sends requests there again once it answers; restarted with --local "
            "it runs the model on this Mac."
        )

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
    ) -> None:
        """Sends one request to the peer and relays its reply: on_headers
        once, on_chunk for each body piece, on_done once with None or why
        the reply ended early. on_idle, when given, runs while the peer is
        silent; if it raises OSError the client left and the peer's
        generation is cancelled. Raises APIError when no peer answers."""
        with self._lock:
            self._cancelled = False
        to = self.peer()
        if to is None:
            raise APIError(503, self.away(), "server_error", retry_after=_RETRY_AFTER)
        up = {}
        for name, value in headers.items():
            if name.lower() not in _HOP_BY_HOP:
                up[name] = value
        events: queue.Queue = queue.Queue()
        worker = threading.Thread(
            target=self._exchange,
            args=(to, method, path, up, body, events),
            name="splash-forward",
            daemon=True,
        )
        worker.start()
        delivered = False
        try:
            while True:
                try:
                    event = events.get(timeout=0.1)
                except queue.Empty:
                    if self._cancelled:
                        if delivered:
                            on_done("cancelled")
                            return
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
                            self.cancel()
                            if delivered:
                                on_done("cancelled")
                            return
                    continue
                kind = event[0]
                if kind == "headers":
                    try:
                        on_headers(event[1], event[2])
                    except Exception:
                        self.cancel()
                        raise
                    delivered = True
                elif kind == "body":
                    try:
                        on_chunk(event[1])
                    except Exception:
                        self.cancel()
                        raise
                elif kind == "error":
                    with self._lock:
                        conn = self._conn
                    if conn is not None:
                        try:
                            conn.close()
                        except OSError:
                            pass
                    raise APIError(
                        503,
                        self._unanswered(to, event[1]),
                        "server_error",
                        retry_after=_RETRY_AFTER,
                    )
                else:  # "done"
                    on_done(event[1])
                    return
        finally:
            with self._lock:
                self._conn = None
            worker.join(timeout=1.0)

    def _exchange(self, to, method, path, up, body, events) -> None:
        """The worker thread: one HTTP exchange with the peer, pushed onto
        `events` as ("headers", status, headers), ("body", chunk) and
        ("done", error_or_None), or ("error", exc) before any headers."""
        conn = http.client.HTTPConnection(to.host, to.port, timeout=3.0)
        with self._lock:
            if self._cancelled:
                events.put(("done", "cancelled"))
                conn.close()
                return
            self._conn = conn
        sent_headers = False
        try:
            conn.request(method, path, body=body, headers=up)
            resp = conn.getresponse()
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
            except OSError:
                # The connection was closed under us, by cancel().
                events.put(("done", "cancelled"))
                return
            events.put(("done", None))
        except Exception as exc:
            if sent_headers:
                events.put(("done", f"cut short: {exc}"))
            else:
                events.put(("error", exc))
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def cancel(self) -> None:
        """Stops the request in flight, if any, by closing its connection
        to the peer. Safe from any thread; idempotent."""
        with self._lock:
            self._cancelled = True
            conn = self._conn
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

    def close(self) -> None:
        """Cancels the request in flight and stops the browser. Idempotent."""
        self.cancel()
        with self._lock:
            if self._closed:
                return
            self._closed = True
        close = getattr(self.browser, "close", None)
        if close is not None:
            try:
                close()
            except AttributeError:
                pass
