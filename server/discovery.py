"""Finding the Macs on this network that run Splash: Bonjour (DNS-SD,
through libSystem's dns_sd library, reached with ctypes) lists the
servers, each server's GET /cluster says what it runs, GET /health times
the round trip, and the route to it says what kind of link it is.

macOS asks once for Local Network permission; if it is refused, Bonjour
answers kDNSServiceErr_PolicyDenied, which error() reports.

Standard library only.
"""

import ctypes
import dataclasses
import functools
import http.client
import ipaddress
import os
import select
import socket
import statistics
import subprocess
import threading
import time
from pathlib import Path

from . import cluster

SERVICE_TYPE = cluster.SERVICE_TYPE
DEFAULT_PORT = 8000
# Seconds between two reads of one server, and the most one read may take.
kReadEvery = 4.0
kReadLimit = 5.0
# Seconds to wait for one Bonjour name to resolve, and between two looks
# at the TXT record an advertiser publishes.
kResolveWait = 5.0
kTxtEvery = 2.0

# DNS-SD flags, protocol, error and record type numbers (dns_sd.h).
kDNSServiceFlagsAdd = 0x2
kDNSServiceInterfaceIndexAny = 0
kDNSServiceProtocol_IPv4 = 0x1
kDNSServiceErr_NoError = 0
kDNSServiceErr_ServiceNotRunning = -65563
kDNSServiceErr_PolicyDenied = -65570
kDNSServiceErr_NoSuchRecord = -65554
kDNSServiceType_TXT = 16


def _run(argv):
    """A command's output, or None when it cannot be run or fails."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _sysctl(name):
    """One sysctl value, or "" when it cannot be read."""
    out = _run(["sysctl", "-n", name])
    return out.strip() if out else ""


def _route_get(target):
    """The route to target as its fields, e.g. {"interface": "en0",
    "gateway": "10.0.0.1"}; {} when there is none."""
    out = _run(["route", "-n", "get", target])
    if not out:
        return {}
    fields = {}
    for line in out.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    return fields


def _ipconfig(iface):
    """An interface's IPv4 address, or "" when it has none."""
    out = _run(["ipconfig", "getifaddr", iface])
    return out.strip() if out else ""


def _interface_for(ipv4):
    """The BSD name of the interface the system routes ipv4 through."""
    return _route_get(ipv4).get("interface", "")


@functools.cache
def _hardware_ports():
    """This Mac's network ports, their names by BSD interface."""
    ports, name = {}, ""
    for line in (_run(["networksetup", "-listallhardwareports"]) or "").splitlines():
        key, _, value = line.partition(": ")
        if key == "Hardware Port":
            name = value
        elif key == "Device":
            ports[value] = name
    return ports


def _interface_kind(bsd):
    """What a BSD interface is: this Mac, Wi-Fi, Ethernet, Thunderbolt or
    just network."""
    if bsd.startswith("lo"):
        return "this Mac"
    port = _hardware_ports().get(bsd, "")
    for kind in ("Wi-Fi", "Thunderbolt", "Ethernet"):
        if kind in port:
            return kind
    return "Ethernet" if "LAN" in port else "network"


def bonjour_error(code):
    """A DNS-SD error code in words."""
    if code == kDNSServiceErr_PolicyDenied:
        return (
            "macOS does not let the app that runs Splash use the local network "
            "(System Settings > Privacy & Security > Local Network)"
        )
    if code == kDNSServiceErr_ServiceNotRunning:
        return "Bonjour (mDNSResponder) is not running"
    return f"Bonjour error {code}"


def this_mac():
    """This Mac as a peer record: host name, chip, RAM and its own link."""
    name = socket.gethostname().removesuffix(".local")
    chip = _sysctl("machdep.cpu.brand_string")
    try:
        ram_gb = round(
            os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3
        )
    except (ValueError, OSError):
        ram_gb = 0
    return cluster.PeerInfo(
        proto=cluster.PROTO,
        name=name,
        chip=chip,
        ram_gb=float(ram_gb),
        link="this Mac",
    )


def lan_address():
    """The IPv4 address of the default route's interface, or "" when this Mac
    is not on a network, read twice a minute: each record holds it."""
    return _lan_address(time.monotonic() // 30)


@functools.lru_cache(maxsize=1)
def _lan_address(_):
    iface = _route_get("default").get("interface", "")
    if iface and not iface.startswith(("lo", "utun")):
        addr = _ipconfig(iface)
        if addr:
            return addr
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Connecting a UDP socket sends nothing; it only picks an address.
        s.connect(("192.0.2.1", 9))
        addr = s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()
    if addr.startswith(("127.", "169.254.")):
        return ""
    return addr


def link_to(ipv4):
    """The kind of link to an address: this Mac, Wi-Fi, Ethernet,
    Thunderbolt or network."""
    try:
        if ipaddress.ip_address(ipv4).is_loopback:
            return "this Mac"
    except ValueError:
        pass
    bsd = _interface_for(ipv4)
    return _interface_kind(bsd) if bsd else "network"


def _peers_file():
    """The file listing peers by address, or None when there is none."""
    path = Path.home() / ".splash" / "peers"
    return path if path.is_file() else None


def named_peers():
    """Peers named by address: SPLASH_PEERS (comma-separated) and the
    lines of ~/.splash/peers, with # comments and blanks dropped, in
    order and without repeats."""
    raw = [os.environ.get("SPLASH_PEERS", "")]
    path = _peers_file()
    if path is not None:
        try:
            raw.extend(path.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            pass
    peers = []
    for item in raw:
        for entry in item.split(","):
            entry = entry.split("#", 1)[0].strip(" \t\r")
            if entry and entry not in peers:
                peers.append(entry)
    return peers


def add_peer(addr):
    """Add a peer address to SPLASH_PEERS for this process."""
    existing = os.environ.get("SPLASH_PEERS", "")
    os.environ["SPLASH_PEERS"] = f"{existing},{addr}" if existing else addr


def split_peer(addr):
    """A peer address as (host, port): host:port when the port is a real
    one, else the whole string as host with the default port."""
    if addr.count(":") == 1:
        host, _, port_text = addr.partition(":")
        if port_text.isdigit() and 1 <= int(port_text) <= 65535:
            return host, int(port_text)
    return addr, DEFAULT_PORT


# The dns_sd bindings, loaded once on first use.
_LIB = None
_LIB_LOCK = threading.Lock()


def _load_dns_sd():
    """Bind the dns_sd functions out of libSystem, with the C prototypes
    from dns_sd.h, including the callback types."""
    lib = ctypes.CDLL(None)
    P = ctypes.c_void_p
    U32 = ctypes.c_uint32
    U16 = ctypes.c_uint16
    E = ctypes.c_int32
    S = ctypes.c_char_p

    RegisterReply = ctypes.CFUNCTYPE(None, P, U32, E, S, S, S, P)
    BrowseReply = ctypes.CFUNCTYPE(None, P, U32, U32, E, S, S, S, P)
    ResolveReply = ctypes.CFUNCTYPE(None, P, U32, U32, E, S, S, U16, U16, P, P)
    GetAddrInfoReply = ctypes.CFUNCTYPE(None, P, U32, U32, E, S, P, U32, P)

    lib.DNSServiceRegister.argtypes = [
        ctypes.POINTER(P),
        U32,
        U32,
        S,
        S,
        S,
        S,
        U16,
        U16,
        S,
        RegisterReply,
        P,
    ]
    lib.DNSServiceRegister.restype = E
    lib.DNSServiceBrowse.argtypes = [ctypes.POINTER(P), U32, U32, S, S, BrowseReply, P]
    lib.DNSServiceBrowse.restype = E
    lib.DNSServiceResolve.argtypes = [
        ctypes.POINTER(P),
        U32,
        U32,
        S,
        S,
        S,
        ResolveReply,
        P,
    ]
    lib.DNSServiceResolve.restype = E
    lib.DNSServiceGetAddrInfo.argtypes = [
        ctypes.POINTER(P),
        U32,
        U32,
        U32,
        S,
        GetAddrInfoReply,
        P,
    ]
    lib.DNSServiceGetAddrInfo.restype = E
    lib.DNSServiceRefSockFD.argtypes = [P]
    lib.DNSServiceRefSockFD.restype = ctypes.c_int
    lib.DNSServiceProcessResult.argtypes = [P]
    lib.DNSServiceProcessResult.restype = E
    lib.DNSServiceRefDeallocate.argtypes = [P]
    lib.DNSServiceRefDeallocate.restype = None
    lib.DNSServiceUpdateRecord.argtypes = [P, P, U32, U16, S, U32]
    lib.DNSServiceUpdateRecord.restype = E

    lib.RegisterReply = RegisterReply
    lib.BrowseReply = BrowseReply
    lib.ResolveReply = ResolveReply
    lib.GetAddrInfoReply = GetAddrInfoReply
    return lib


def _dns_sd():
    """The dns_sd bindings, loaded on first use."""
    global _LIB
    with _LIB_LOCK:
        if _LIB is None:
            _LIB = _load_dns_sd()
        return _LIB


class Advertiser:
    """Advertises this Splash server over Bonjour on every interface,
    under the computer's own name, with its peer record as the TXT
    record, refreshed as the record changes."""

    def __init__(self, port, info, on_error=None, service=SERVICE_TYPE):
        """`on_error` is told why advertising stopped working, each time it
        does."""
        self._port = port
        self._info = info
        self._on_error = on_error
        self._service = service
        self._lock = threading.Lock()
        self._error = ""
        self._closed = threading.Event()
        self._ref = None
        self._callback = None
        self._thread = threading.Thread(
            target=self._run, name="splash-advertise", daemon=True
        )
        self._thread.start()

    def _failed(self, reason):
        with self._lock:
            known, self._error = self._error, reason
        if reason and reason != known and self._on_error is not None:
            self._on_error(reason)

    def _registered(self, ref, flags, err, name, regtype, domain, context):
        self._failed("" if err == kDNSServiceErr_NoError else bonjour_error(err))

    def _run(self):
        try:
            lib = _dns_sd()
        except (OSError, AttributeError) as e:
            self._failed(f"Bonjour is not available: {e}")
            return
        while not self._closed.is_set():
            txt = cluster.encode_txt(self._info())
            ref = ctypes.c_void_p()
            callback = lib.RegisterReply(self._registered)
            self._callback = callback
            err = lib.DNSServiceRegister(
                ctypes.byref(ref),
                0,
                kDNSServiceInterfaceIndexAny,
                None,
                self._service.encode(),
                None,
                None,
                socket.htons(self._port),
                len(txt),
                txt,
                callback,
                None,
            )
            if err != kDNSServiceErr_NoError:
                self._failed(bonjour_error(err))
                self._closed.wait(5.0)
                continue
            with self._lock:
                self._ref = ref
            self._serve(lib, ref, txt)
            with self._lock:
                ref, self._ref = self._ref, None
            if ref:
                lib.DNSServiceRefDeallocate(ref)
            if not self._closed.is_set():
                self._closed.wait(2.0)

    def _serve(self, lib, ref, txt):
        """Reads the ref until closed or failing; updates the TXT record
        as it changes."""
        fd = lib.DNSServiceRefSockFD(ref)
        next_txt = time.monotonic() + kTxtEvery
        while not self._closed.is_set() and fd >= 0:
            try:
                ready, _, _ = select.select([fd], [], [], 1.0)
            except (OSError, ValueError):
                break
            if self._closed.is_set():
                break
            if ready:
                err = lib.DNSServiceProcessResult(ref)
                if err != kDNSServiceErr_NoError:
                    self._failed(bonjour_error(err))
                    break
            now = time.monotonic()
            if now >= next_txt:
                next_txt = now + kTxtEvery
                fresh = cluster.encode_txt(self._info())
                if fresh != txt:
                    err = lib.DNSServiceUpdateRecord(ref, None, 0, len(fresh), fresh, 0)
                    if err == kDNSServiceErr_NoError:
                        txt = fresh

    def error(self):
        """Why advertising is not working, or "" while it is."""
        with self._lock:
            return self._error

    def close(self):
        """Stops advertising; Bonjour says goodbye when the ref is
        deallocated. Idempotent."""
        self._closed.set()
        self._thread.join(3.0)
        if self._thread.is_alive():
            # It will notice the close within a second and deallocate the
            # ref itself; touching the ref from here could race it.
            return
        with self._lock:
            ref, self._ref = self._ref, None
        if ref:
            try:
                _dns_sd().DNSServiceRefDeallocate(ref)
            except (OSError, AttributeError):
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _get(conn, path, most, deadline):
    """The body of a 200 of at most `most` bytes, read by `deadline`
    (time.perf_counter); None for another answer."""
    conn.request("GET", path)
    response = conn.getresponse()
    body = b""
    while piece := response.read1(most + 1 - len(body)):
        body += piece
        if len(body) > most or time.perf_counter() > deadline:
            conn.close()
            return None
    return body if response.status == 200 else None


def _cut(conn):
    """Ends a read under way on the connection `conn` has, and any after it."""
    conn.timeout = 0.001
    sock = conn.sock
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class _Entry:
    """One server the browser knows of, by Bonjour name or by address."""

    def __init__(self, name, named=False):
        self.name = name
        self.domain = "local."
        self.ifaces = set()
        self.resolved = False
        self.target = ""
        self.port = 0
        self.txt = None
        self.addrs = set()
        self.info = None
        self.read = False
        self.fails = 0
        self.read_at = 0.0
        self.reading = False
        self.resolving = False
        self.retry_at = 0.0
        self.named = named


class Browser:
    """Finds the Splash servers on this network with Bonjour and the
    named peers, reads each one's /cluster and times /health, and keeps
    the list fresh."""

    def __init__(self, service=SERVICE_TYPE, peers=()):
        self._service = service
        self._lock = threading.Lock()
        self._entries = {}
        self._error = ""
        self._closed = False
        self._threads = []
        self._callbacks = []
        self._browse_ref = None
        self._t0 = time.monotonic()
        for addr in list(peers) or named_peers():
            entry = _Entry(addr, named=True)
            entry.resolved = True
            entry.port = split_peer(addr)[1]
            entry.addrs = {split_peer(addr)[0]}
            self._entries["@" + addr] = entry
        self._start(self._browse_loop)
        self._start(self._reader_loop)

    def _start(self, fn, *args):
        """Runs fn on a new daemon thread, kept for close()."""
        t = threading.Thread(target=fn, args=args, name=fn.__name__, daemon=True)
        with self._lock:
            if self._closed:
                return None
            # A finished thread, as each read of a server is one, goes.
            self._threads = [one for one in self._threads if one.is_alive()]
            t.start()
            self._threads.append(t)
        return t

    # -- Bonjour browsing -------------------------------------------------

    def _browsed(self, ref, flags, ifindex, err, name, regtype, domain, context):
        if err != kDNSServiceErr_NoError:
            with self._lock:
                self._error = bonjour_error(err)
            return
        if not name:
            return
        sname = name.decode("utf-8", "replace")
        dom = domain.decode("utf-8", "replace") if domain else "local."
        start = False
        with self._lock:
            entry = self._entries.get(sname)
            if flags & kDNSServiceFlagsAdd:
                if entry is None:
                    entry = _Entry(sname)
                    self._entries[sname] = entry
                entry.ifaces.add(ifindex)
                entry.domain = dom
                if not entry.resolved and not entry.resolving:
                    start = True
            else:
                if entry is None:
                    return
                entry.ifaces.discard(ifindex)
                if entry.ifaces:
                    return
                del self._entries[sname]
        if start:
            self._start_resolve(sname)

    def _browse_loop(self):
        try:
            lib = _dns_sd()
        except (OSError, AttributeError) as e:
            with self._lock:
                self._error = f"Bonjour is not available: {e}"
            return
        callback = lib.BrowseReply(self._browsed)
        self._callbacks.append(callback)
        while not self._closed:
            ref = ctypes.c_void_p()
            err = lib.DNSServiceBrowse(
                ctypes.byref(ref),
                0,
                kDNSServiceInterfaceIndexAny,
                self._service.encode(),
                None,
                callback,
                None,
            )
            if err != kDNSServiceErr_NoError:
                with self._lock:
                    self._error = bonjour_error(err)
                return
            with self._lock:
                self._browse_ref = ref
            fd = lib.DNSServiceRefSockFD(ref)
            while not self._closed and fd >= 0:
                try:
                    ready, _, _ = select.select([fd], [], [], 0.25)
                except (OSError, ValueError):
                    ready = []
                if self._closed:
                    break
                if ready:
                    err = lib.DNSServiceProcessResult(ref)
                    if err != kDNSServiceErr_NoError:
                        with self._lock:
                            self._error = bonjour_error(err)
                        break
            with self._lock:
                ref, self._browse_ref = self._browse_ref, None
            if ref:
                lib.DNSServiceRefDeallocate(ref)
            if not self._closed:
                self._sleep(2.0)

    def _start_resolve(self, key):
        """Starts resolving a Bonjour name once, if it is still wanted."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.resolving or self._closed:
                return
            entry.resolving = True
        self._start(self._resolve_entry, key)

    def _resolve_entry(self, key):
        """Resolves one Bonjour name to host, port and TXT, then reads it
        once. On failure it is retried later."""
        lib = _dns_sd()
        got = {}

        def reply(
            ref,
            flags,
            ifindex,
            err,
            fullname,
            hosttarget,
            port,
            txt_len,
            txt_ptr,
            context,
        ):
            if err == kDNSServiceErr_NoError and hosttarget:
                got["host"] = hosttarget.decode("utf-8", "replace")
                got["port"] = socket.ntohs(port)
                got["txt"] = ctypes.string_at(txt_ptr, txt_len) if txt_ptr else b""

        # The callback stays referenced by this frame until the ref is
        # deallocated below, so the daemon can never call freed code.
        callback = lib.ResolveReply(reply)
        with self._lock:
            entry = self._entries.get(key)
            gone = entry is None or self._closed
            name = entry.name.encode() if not gone else b""
            domain = entry.domain.encode() if not gone else b""
        if gone:
            self._end_resolve(key)
            return
        ref = ctypes.c_void_p()
        err = lib.DNSServiceResolve(
            ctypes.byref(ref),
            0,
            kDNSServiceInterfaceIndexAny,
            name,
            self._service.encode(),
            domain,
            callback,
            None,
        )
        if err == kDNSServiceErr_NoError:
            fd = lib.DNSServiceRefSockFD(ref)
            deadline = time.monotonic() + kResolveWait
            while not self._closed and not got and time.monotonic() < deadline:
                try:
                    ready, _, _ = select.select([fd], [], [], 0.25)
                except (OSError, ValueError):
                    break
                if ready and lib.DNSServiceProcessResult(ref) != kDNSServiceErr_NoError:
                    break
            lib.DNSServiceRefDeallocate(ref)
        job = None
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if got:
                    entry.resolved = True
                    entry.target = got["host"]
                    entry.port = got["port"]
                    entry.txt = cluster.decode_txt(got["txt"])
                    entry.addrs = {entry.target} if entry.target else set()
                    # Only a Splash server is read; others are ignored.
                    if entry.txt.proto != cluster.PROTO:
                        entry.resolved = False
                entry.resolving = False
                if not entry.resolved:
                    entry.retry_at = time.monotonic() + 3.0
                if entry.resolved and not entry.reading and entry.addrs:
                    entry.reading = True
                    job = (sorted(entry.addrs), entry.port)
        if job is not None:
            self._read_entry(key, *job)

    def _end_resolve(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.resolving = False
                entry.retry_at = time.monotonic() + 3.0

    # -- Reading servers --------------------------------------------------

    def _reader_loop(self):
        """Reads each resolved server now and then, every kReadEvery."""
        while not self._closed:
            now = time.monotonic()
            jobs = []
            retries = []
            with self._lock:
                for key, entry in self._entries.items():
                    if not entry.resolved:
                        if (
                            not entry.resolving
                            and entry.retry_at
                            and now >= entry.retry_at
                        ):
                            retries.append(key)
                        continue
                    if entry.reading or not entry.addrs:
                        continue
                    if entry.read and now - entry.read_at < kReadEvery:
                        continue
                    entry.reading = True
                    jobs.append((key, sorted(entry.addrs), entry.port))
            for key in retries:
                self._start_resolve(key)
            for job in jobs:
                self._start(self._read_entry, *job)
            time.sleep(0.2)

    def _addr_info(self, hostname):
        """IPv4 addresses for a Bonjour hostname, from a one-shot
        DNSServiceGetAddrInfo query; [] when none arrive in time."""
        lib = _dns_sd()
        found = []

        def reply(ref, flags, ifindex, err, host, addr, ttl, context):
            if err != kDNSServiceErr_NoError or not addr:
                return
            if not flags & kDNSServiceFlagsAdd:
                return
            # Darwin's sockaddr_in: sin_len, sin_family, sin_port, sin_addr.
            family = ctypes.c_uint8.from_address(addr + 1).value
            if family == socket.AF_INET:
                found.append(socket.inet_ntoa(ctypes.string_at(addr + 4, 4)))

        # Referenced by this frame until the ref is deallocated below.
        callback = lib.GetAddrInfoReply(reply)
        ref = ctypes.c_void_p()
        err = lib.DNSServiceGetAddrInfo(
            ctypes.byref(ref),
            0,
            kDNSServiceInterfaceIndexAny,
            kDNSServiceProtocol_IPv4,
            hostname.encode(),
            callback,
            None,
        )
        if err != kDNSServiceErr_NoError:
            return []
        fd = lib.DNSServiceRefSockFD(ref)
        deadline = time.monotonic() + 2.0
        while not self._closed and not found and time.monotonic() < deadline:
            try:
                ready, _, _ = select.select([fd], [], [], 0.25)
            except (OSError, ValueError):
                break
            if ready and lib.DNSServiceProcessResult(ref) != kDNSServiceErr_NoError:
                break
        lib.DNSServiceRefDeallocate(ref)
        return found

    def _read_entry(self, key, addrs, port):
        """Reads one server and stores the result on its entry."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            target = entry.target
            named = entry.named
        # By its number: a server answers another Mac's requests that name it
        # by address, and one by host name where it allows the name alone.
        hosts = list(addrs)
        found = self._addr_info(target) if target and not named else []
        if not found:
            try:
                infos = socket.getaddrinfo(
                    target or hosts[0], port, socket.AF_INET, socket.SOCK_STREAM
                )
                found = [ai[4][0] for ai in infos]
            except OSError:
                pass
        hosts = found or hosts
        if any(link_to(h) == "this Mac" for h in hosts):
            hosts = ["127.0.0.1"] + [h for h in hosts if h != "127.0.0.1"]
        m = self._read_server(hosts, port)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            if self._closed:
                entry.reading = False
                return
            entry.reading = False
            entry.read_at = time.monotonic()
            if m is not None:
                entry.info = m
                entry.read = True
                entry.fails = 0
            else:
                entry.fails += 1

    def _read_server(self, hosts, port):
        """The peer record of the first host that answers /cluster and
        /health, with its round trip and link; None when none does."""
        for host in hosts:
            conn = cut = None
            try:
                conn = http.client.HTTPConnection(host, port, timeout=1.0)
                # Whatever it sends a byte at a time, its headers too.
                cut = threading.Timer(kReadLimit, _cut, (conn,))
                cut.daemon = True
                cut.start()
                deadline = time.perf_counter() + kReadLimit
                body = _get(conn, "/cluster", cluster.kMaxClusterBody, deadline)
                if body is None:
                    continue
                m = cluster.parse_cluster(body)
                if m is None or m.proto != cluster.PROTO:
                    continue
                times = []
                for _ in range(3):
                    if time.perf_counter() >= deadline:
                        break
                    t = time.perf_counter()
                    if _get(conn, "/health", 4096, deadline) is not None:
                        times.append((time.perf_counter() - t) * 1000)
                if not times:
                    continue
                m.rtt_ms = max(0.01, statistics.median(times))
                m.host = host
                m.port = port
                m.link = link_to(host)
                return m
            except (OSError, TimeoutError, ValueError, http.client.HTTPException):
                pass
            finally:
                if cut is not None:
                    cut.cancel()
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
        return None

    # -- What was found ---------------------------------------------------

    def _peer_for(self, entry):
        """One entry as a peer record, or None when there is nothing to
        say about it yet."""
        if entry.read and entry.fails < 2:
            return entry.info
        if entry.read:
            return dataclasses.replace(entry.info, rtt_ms=-1)
        if entry.fails > 0:
            host = sorted(entry.addrs)[0] if entry.addrs else ""
            if entry.named:
                return cluster.PeerInfo(
                    proto=cluster.PROTO,
                    name=entry.name,
                    host=host,
                    port=entry.port,
                    rtt_ms=-1,
                )
            m = dataclasses.replace(entry.txt) if entry.txt else cluster.PeerInfo()
            # Any host names itself, and the name reaches a terminal.
            m.name = m.name or "".join(
                c if c.isprintable() else "?" for c in entry.name
            )
            m.host = host
            m.port = entry.port
            m.rtt_ms = -1
            return m
        return None

    def peers(self):
        """The peers found so far: answered servers with their round
        trip, ones that have gone quiet marked rtt_ms -1, and ones that
        never answered as far as they are known."""
        out = {}
        with self._lock:
            for key, entry in self._entries.items():
                m = self._peer_for(entry)
                if m is None:
                    continue
                m = dataclasses.replace(m, named=entry.named)
                # A server found by name and by address is one, which answers
                # where either does.
                known = out.get(m.id or key)
                if known is None or known.rtt_ms < 0 <= m.rtt_ms:
                    out[m.id or key] = m
        return list(out.values())

    def wait(self, seconds):
        """Waits until seconds after the browser started, then up to a
        second more for a found peer to be read."""
        end = self._t0 + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(0.05, left))
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            with self._lock:
                pending = any(
                    e.resolved and not e.read and e.fails == 0
                    for e in self._entries.values()
                )
            if not pending:
                break
            time.sleep(0.05)

    def error(self):
        """Why Bonjour browsing is not working, or "" while it is."""
        with self._lock:
            return self._error

    def _sleep(self, seconds):
        """Sleeps in short steps so close() is noticed quickly."""
        end = time.monotonic() + seconds
        while not self._closed:
            left = end - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(0.05, left))

    def close(self):
        """Stops browsing and reading. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            threads = list(self._threads)
        deadline = time.monotonic() + 2.0
        me = threading.current_thread()
        for t in threads:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            if t is me:
                continue
            t.join(min(left, 0.5))
        if any(t.is_alive() and t is not me for t in threads):
            # A live thread still owns its ref; it cleans up when it sees
            # the close, and touching the ref from here could race it.
            return
        with self._lock:
            ref, self._browse_ref = self._browse_ref, None
        if ref:
            try:
                _dns_sd().DNSServiceRefDeallocate(ref)
            except (OSError, AttributeError):
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
