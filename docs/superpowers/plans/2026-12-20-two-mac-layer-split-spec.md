# Two-Mac Layer Split — Spec

Condensed from kapitsa's `usage.md` §"Flash-Next across Macs" and `src/model/remote.h`, `src/cluster/{pipe,stage,place,wire}.{h,cpp}`, `src/server/{pair,stage_cmd}.cpp` (nace-ai/kapitsa, read 2026-12-20), applied to Splash's runtime (`runtime/model/QwenTarget.hpp`, `Qwen4ExpTarget`, `Runtime`) and server (`server/`, `install/launcher.py`). It follows the milestone-1 cluster plan (`docs/superpowers/plans/2026-12-19-two-mac-cluster.md`: discovery, `/cluster`, `splash cluster`, routing to a Mac that holds a model whole).

## Behavior

- Several Macs run one Qwen4 model together, each holding a run of its layers in memory. The Mac that takes the requests, the head, holds the first layers (the embedding, the PLE n-gram block, the final mix, the LM head and the MTP head); every other Mac runs `splash stage` and holds a run of the layers after them.
- A stage listens on port 9330 (`--port P`) on every network of the Mac (`--host H` narrows that) and reports the GPU memory it may use (`--mem-budget GB`; default Metal's working set less a margin) and its memory bandwidth, so the head gives it the layers that fit.
- The head connects with `serve --split HOST:PORT,...` (one address per stage, in the order of their layers, or just one) and asks each stage for its memory and speed; it places the layers so the pass is fastest (each Mac's layers cost their decode bytes over its bandwidth, one Mac after another), loads its own share, and runs the model. `--layers A-B` on a stage keeps those layers instead (1-based, inclusive; every stage must be started with it then).
- A pass runs the head's layers, goes to the first stage, on through the others and back to the head: one hand-off per Mac whatever its rows (a decode step: 1 row; a verify of the MTP head's drafts: several), so a verify costs the network what a token does. The rows travel as the fp32 state the layers read and write, so a split model's outputs are the same bits as the whole model on one Mac.
- Every Mac needs the model's prepared target files, the same ones: the head and each stage compare a digest of them at the handshake and refuse a split whose files differ. A stage needs no MTP head and no PLE table of its own share unless its layers include the PLE block (the head keeps it).
- A stage serves one head at a time and waits for the next when it leaves. The head waits for each pass's rows on the CPU, not the GPU. When a stage stops answering, the request in flight ends with an error that says so, later ones fail at once, and the head can run alone again (its own share is a valid model).
- Two Macs that would each stream the same model from the SSD pair on their own when between them they hold it in memory: each becomes the stage of the one that started first, which is the head, and loads its share again for the few seconds that takes. A head that decodes slower split than alone runs alone again and does not pair with those Macs again. `--local` and `--private` keep a server out of pairing.
- The cluster peer record (milestone 1) gains the split's fields: `stage_port` (a stage's listening port, else 0) and `stage_of` (a stage's head's id, else ""), which `/cluster` and `splash cluster` already carry and show (`stage` of the Mac whose split it holds layers of).

## Out of scope for this plan

- Automatic pairing of more than two Macs, and joining a running split as a spare stage.
- The desktop app's UI for split options; `splash stage` and `serve --split` are launcher/server flags.
- Any model family but Qwen4 (Qwen3.8-Flash-Next and Qwen4-35B-A3B): the split hooks are the Qwen4 target's.
