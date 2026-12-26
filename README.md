# Splash Cluster

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**One language model across two Macs, over a Thunderbolt cable.**

Splash Cluster runs Qwen4-35B-A3B, Muse Glimmer 1.5 30B or Mistral 5 Nano
(NemoChonk-Nano-95B-A7B) on two Apple silicon Macs together. Each Mac holds half of the layers, so the pair takes models and
contexts that neither has the memory for. It serves the OpenAI and Anthropic
APIs, a chat page and coding agents, as one server.

It is a fork of [paperniuk/splash](https://github.com/paperniuk/splash), the
M1 and M2 port of [Inco's Splash](https://github.com/incoai/splash), version
1.9.2-m1. It is an independent project: neither Inco nor paperniuk makes or
supports it, so please report problems in
[this repository's issues](https://github.com/Skibidiboi2000/splash-cluster/issues).
[Credits](#credits) says who wrote what.

## What this fork adds

- **A model split by layers.** One Mac, the head, serves the requests and runs
  the first layers; the other, the stage, runs the rest. While the stage reads
  one part of a long prompt, the head already reads the next.
- **Both GPUs on every layer.** With one request, a split leaves one Mac idle
  while the other works. For Muse Glimmer GGUFs, both Macs run each layer's
  feed-forward part together, and for Mistral 5 Nano each Mac runs the routed
  experts of the other's layers. A lone request is then about 1.3 to 1.5 times as
  fast.
- **Several requests at once**, prompt reuse between turns, images, and
  speculative decoding with DFlash2 drafts, all across the two Macs.
- **Recovery.** If a Mac, its engine or the cable goes away, the head restarts
  its engine and connects again by itself.
- **Finding other Macs.** `splash cluster` lists the servers on your network, and
  `--cluster-route` sends requests to one that holds the same model.

Everything the parent projects do on one Mac still works.

## Speed

Two MacBook Pros with a 14-core M1 Pro and 32 GB each, joined by Thunderbolt.
Temperature 0, low reasoning effort, a few prompts of each kind, December 2026.

| Tokens per second | Muse Glimmer 1.5 30B, INT4-Q4_K | Mistral 5 Nano 95B-A7B, IQ2_S³ | Qwen4-35B-A3B, UD-Q6_K_XL¹ |
| --- | ---: | ---: | ---: |
| Chat | 21 | 31 | 43 |
| Writing code | 36 | 41 | 71 |
| Copying or editing code | 45 | 84 | 102 |
| Two requests at once, in total | 43 | 42 | 122 |
| Reading a prompt of 5K to 16K tokens | 213² | 400⁴ | 737 to 783 |

¹ Measured on a fine-tune of Qwen4-35B-A3B in the same format, with a 1M-token
context. It keeps about 28 GiB of weights in memory, more than one 32 GB Mac gives
its GPU.
² A prompt of 8K tokens.
³ [ISTA-DASLab's GSQ-RCO files](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF),
with a 1M-token context and no reasoning.
⁴ A prompt of 14K tokens; one of 73K took 183 seconds, 397 tokens per second. In the first
minute or two after a start it can fall to 260 while macOS compresses the weights.

With `--split-share off`, where each Mac runs its own layers alone, Muse Glimmer
writes 14 tokens per second in chat and 27 in code. Sharing the layers draws
more power: about 30 W for both Macs in place of 21, some 10% more energy a
token.

## Set up two Macs

You need two Apple silicon Macs with macOS 26.4 or later, a Thunderbolt cable
between them, and on each one Xcode 26 or newer and Python 3.12 to 3.14. There
is no prebuilt release yet.

**1. Give the cable addresses.** On each Mac open System Settings › Network ›
Thunderbolt Bridge, and set IPv4 to manual: `10.55.0.1` on the first Mac,
`10.55.0.2` on the second, subnet mask `255.255.255.0`. `ping 10.55.0.2` from
the first Mac should answer in about a millisecond.

**2. Build it on both Macs.**

```bash
git clone https://github.com/Skibidiboi2000/splash-cluster.git
cd splash-cluster
make -j4
```

If the build misses the Metal compiler, run
`xcodebuild -downloadComponent MetalToolchain` first.

**3. Start the second Mac, the stage.**

```bash
./splash stage --model meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K --max-context 128K
```

**4. Start the first Mac, the head,** with the same model and options:

```bash
./splash serve --model meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K --max-context 128K \
  --split 10.55.0.2:9330
```

The first start downloads the model on each Mac and takes some minutes to
prepare. Once the head prints `Ready`, open <http://127.0.0.1:8000> on it, or
start an installed agent there with `./splash opencode`, `claude`, `codex`,
`hermes` or `pi`.

To start and stop both Macs from a third computer over SSH, see
[`dev/tools/two_macs.py`](dev/tools/two_macs.py).

### Options for two Macs

| Option | Purpose |
| --- | --- |
| `--split HOST:PORT` | On the head: the stage's address. |
| `--stage-port PORT` | On the stage: the port it listens on. Default: 9330. |
| `--split-layers A-B` | On the stage: the layers it holds. Default: the second half. |
| `--split-share off` | On both: each Mac runs its own layers alone. Default: `auto`. |

[A model across Macs](docs/server.md#a-model-across-macs) has the details, and
[Several Macs](docs/server.md#several-macs) covers `splash cluster` and
`--cluster-route`.

### Limits

- Exactly two Macs, and only Qwen4, Muse Glimmer and NemoChonk (Mistral 5 Nano)
  models. All were tested as GGUFs.
- Sharing every layer is for Muse Glimmer GGUFs. It is on by default on M1 and
  M2 Macs with the memory for it, takes 3.3 GiB on each Mac, and was measured on
  the M1 Pro alone. It helps one request at a time: prompts, several requests, and answers
  held to a JSON schema run without it.
- Mistral 5 Nano's 1M-token context needs about 25 GB of GPU memory on each Mac.
  A 32 GB Mac gives that only with a raised limit, `sudo sysctl
  iogpu.wired_limit_mb=28000` after each start of macOS, and `--max-memory 27G`.
- The connection between the Macs has no password and no encryption. Keep it on
  the cable, never on a network you do not trust.
- The SSD prompt cache is off for a split model.
- Wi-Fi is too slow for the rows of a prompt.

## Run it on one Mac

```bash
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

For one Mac alone the parent projects are the better choice, as both have
prebuilt releases: [paperniuk/splash](https://github.com/paperniuk/splash) on M1
and M2, and [official Splash](https://github.com/incoai/splash) on M3 and newer.

## Models

Splash picks the DFlash2 draft that belongs to each model.

| Model | Example | Two Macs |
| --- | --- | --- |
| Qwen4-35B-A3B | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | Yes |
| Muse-Glimmer-1.5-30B | `meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` | Yes, sharing every layer |
| Qwen3.8-27B | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` | No |
| Qwen3.6-35B-A3B | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` | No |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | `unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL` | No |
| Qwen3.8-Flash-Next | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0` | No |
| Flint | `unsloth/flint-GGUF:UD-Q4_K_XL` | No |
| Inkling-2-Mini | `unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M` | No |

Use `--model OWNER/REPO:VARIANT` for another variant of a GGUF, and see
[Models](docs/models.md) for every format, LoRA adapters and local files.

## Use the API

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

OpenAI Chat Completions, Responses and Completions and Anthropic Messages work,
with streaming, tool calls, JSON Schema output, images and PDFs. The server
listens on this Mac alone and asks for no key. To reach it from others, pass
`--host 0.0.0.0` together with `--api-key`.

## Documentation

- [Server](docs/server.md): every option, memory and context, two Macs.
- [API](docs/api.md): endpoints, fields, limits and errors.
- [Models](docs/models.md): formats, drafts, vision and local files.
- [Internals](docs/internals.md) and [Validate](docs/validate.md): how it works,
  and how to test it.

## Credits

- [Inco](https://github.com/incoai/splash) wrote Splash: the engine, the server,
  the app, and the DFlash2 drafts of most models.
- [paperniuk](https://github.com/paperniuk/splash) and the contributors to that
  fork ported it to M1 and M2: the Metal kernels for those GPUs and prefill on
  their Neural Engine.
- [@tvillaluz](https://github.com/tvillaluz) wrote the faster Q4_K kernels for M1
  and M2, taken here from
  [paperniuk/splash#201](https://github.com/paperniuk/splash/pull/201) before
  that project merged them.
- This fork adds what runs a model across two Macs.

If it is useful to you, please star the projects it stands on too.

## License

[Apache-2.0](LICENSE), as Splash is. GGUF kernels include MIT-licensed material
from llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Models keep
their own licenses.
