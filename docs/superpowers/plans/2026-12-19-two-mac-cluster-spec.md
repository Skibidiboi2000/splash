# Two-Mac Clustering — Spec

Condensed from kapitsa's `usage.md` §"Several Macs" and `src/cluster/{cluster,discovery}.{h,cpp}`, `src/server/route.cpp` (nace-ai/kapitsa, fetched 2026-12-19), applied to Splash's server (`docs/server.md`, `server/server.py`). Milestone 1 only: discovery, `/cluster`, `splash cluster`, and routing requests to a Mac that holds the model whole. Layer-splitting (`kapitsa stage` / `--split`) is a later milestone.

## Behavior

- Every `splash serve` started on a LAN address (`--host 0.0.0.0` or a specific non-loopback address) registers itself over Bonjour as service `_splash._tcp` with a TXT record holding: protocol version (`proto=1`), a random id per server process (16 hex), the model it serves, whether it holds the model whole in memory (`whole=1`), its RAM in GB (`ram`), its recent decode speed (`tps`). `GET /cluster` returns the same in full as JSON.
- A server started with `--private`, or with a loopback `--host` (`127.0.0.1`, `localhost`, `::1`, or a UNIX socket), is not advertised, does not answer `GET /cluster` (404), and sends no request elsewhere.
- `GET /cluster` JSON fields: `proto, id, name, chip, ram_gb, budget_gb, free_gb, model, whole, tok_s, version, port, host, routes_to, since, stage_port, stage_of, rtt_ms, link` (unknown future fields are kept and passed through).
- A Mac that would not hold the model it is asked for whole sends its `/v1` requests to a Mac on the network that does, as if that Mac were its own server. "Whole" = in memory: no routed experts and no PLE table stream from the SSD. It looks for a server that runs the same model base name (`qwen3.8-flash-next` from `Qwen3.8-Flash-Next:4bit`) whole and answers: same variant first, else the most precise variant (bf16 > 8-bit > 6-bit > ... > 2-bit), then the shortest round trip, then the fastest. If found, nothing downloads or loads locally.
- Every `/v1` request (Chat Completions, Messages, count_tokens, Responses, model list) is forwarded with its headers, API key included, and the reply relayed as it comes back, stream chunks chunk by chunk.
- While the peer does not answer (asleep, stopped, off network), requests get 503 with Retry-After and the API's own error shape; the server keeps looking and sends there again when it is back, or to another Mac that runs the model whole. `--local` runs the model on this Mac anyway; `--cluster-route` (`SPLASH_CLUSTER_ROUTE=1`) routes whenever another server runs the model whole, even if this Mac could.
- `splash cluster` (alias `splash macs`) lists the Macs on the network running Splash after about 2 seconds: this Mac first, then each server with chip and memory, model served, how it runs it (`in memory`, `streams from SSD`, `proxy` to the Mac it forwards to), recent decode speed, and the link to it (this Mac, Wi-Fi, Ethernet, Thunderbolt, network) with the median round trip of three. A server listed by Bonjour that does not answer shows as `not answering`. `--json` gives the same as JSON; `--watch` keeps it up to date until Ctrl+C.
- Many Wi-Fi networks do not pass Bonjour between computers. Name peers by address instead: `--peer HOST[:PORT]` (port 8000 default) on `splash serve` or `splash cluster`, `SPLASH_PEERS=host[:port],...` for any command, or one per line in `~/.splash/peers` (`#` comments). Peers found both ways count once.
- macOS asks once whether the app that runs Splash may find devices on the local network; refused, nothing is found or advertised. With the macOS firewall on, incoming connections must be allowed too.

## Out of scope for this plan

- Layer splitting across two Macs (kapitsa's `kapitsa stage`, `serve --split`, `pair.cpp`): each Mac holds a run of layers, a pass goes around the ring. Requires native runtime changes (the layer loop, a TCP wire protocol, a placement planner). A later plan builds on the peer record and discovery here.
- The desktop app's UI for cluster options; `--peer` etc. are launcher/server flags only for now.
