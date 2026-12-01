# HOOD — Kitchen-Lean Weight-Space Runtime & Workbench

Weight-space surgery for a small language model, with every edit staged, checked
against a probe baseline, and committed only when it passes. The workbench is a
hand-built instrument UI served on loopback and shown either in a native WebKit
window (`wry` + `tao`) or in any browser via `--headless`. A **Models** overlay
adds an LM Studio-style library: browse Hugging Face GGUF repos, see which
quantisations this Mac can actually run, download them, load one locally and
chat with it through llama.cpp.

```
products/HOOD
├── crates/wsp-core      weight store, copy-on-write transactions, graph IR, safety, eval gate, session
├── crates/wsp-backend   compute backends (tiled CPU; optional wgpu) and shared interpreter
├── crates/wsp-runtime   engine lifecycle, lineage, checkpoints, telemetry, workbench state
├── crates/wsp-ui        loopback HTTP API + embedded UI + native WebKit shell
│                        hub.rs: Hugging Face browse, downloads, llama.cpp runner
│                        client.rs: terminal model session (`hood chat`, `hood export`)
├── models/kitchen.json  demo model manifest (dim 16, vocab 12, 3 probes, 2 hooks)
└── docs/ui-loop         design log, audit script, review screenshots
```

## Run it

```sh
cargo run -p wsp-ui                       # native WebKit window (1440×900, min 1120×700), tiled CPU
cargo run -p wsp-ui --features gpu        # same window, wgpu/Metal projections
cargo run -p wsp-ui -- --headless --port 8811
cargo run -p wsp-ui -- --headless --port 8811 --demo-latency 8000   # see the pending state
```

`--checkpoints <dir>` sets where `Save checkpoint` writes (default `./checkpoints`).
The server binds `127.0.0.1` only; no CDN, no bundler, no network calls in the runtime.

To see the real error card without stopping the server, open `/?state=fail`
(review fixture; it throws inside the boot path and renders the same card a dead
API produces).

## What the UI answers

| Pane | Question | Contents |
| --- | --- | --- |
| Weights | What does the model hold? | weight list, selected weight (min / max / norm, value heatmap), and one disclosure with model shape, tolerance, memory tables, hook switches and checkpoint |
| Edit | What changes, and can I undo it? | Replace / Add / Memory / Hook, slice + values with inline validation, a “What changes” old → new table, Patch JSON and History behind disclosures, pinned Apply / Undo bar |
| Check | Did it pass, and what moved? | one-line safety guard, a verdict with “N of M checks passed” and latency, compact per-check drift with candidate tokens, a prompt runner with logits, Vocabulary disclosure |
| Status bar | What do I do next, what just happened? | one plain-language sentence, memory, shortcuts |

Below 1100 px the panes stack (Weights → Edit → Check) and the page scrolls,
with Apply / Undo stuck to the bottom of the Edit pane; at 1100 px and wider the
fixed three-pane workbench is unchanged. The native window's 1120 px minimum
means it always uses the three-pane layout.

The panes open on what a person needs first; counts, JSON, lineage, memory
tables, hook descriptions and the vocabulary live behind disclosures instead of
competing for attention. States are designed rather than defaulted: skeleton
loading, boot error with cause + retry, pending apply (`Checking…`), blocked by
the safety guard, rejected by the probe gate, saved, and undone. Empty states exist
for a model without tables/hooks/probes. Colour is never the only signal: every
chip carries text, and pass/fail/warn also differ in border and background.

## Models (local GGUF runner)

The top-bar **Models** button opens a library backed by Hugging Face and
llama.cpp. It is the only part of HOOD that uses the network; the core engine
stays offline.

- **Discover** queries the Hugging Face API for GGUF repos (text models only),
  then reads each repo's file list, sizes and quantisation labels. Paste an
  `owner/repo` id to open one directly.
- **Fit** uses total RAM `R` from `hw.memsize`. A quant "Runs well" when
  `0.70·R − size ≥ 1.5 GB`, is a "Tight fit" when the headroom is at least
  0.4 GB, and is "Too large" otherwise. Discover lists only repos with at least
  one quant that is not too large.
- **Download** streams into `~/Library/Application Support/HOOD/models/<owner>__<repo>/`
  with byte progress and a Cancel button. Bytes land in `.part`, are renamed on
  completion, and a small `.json` sidecar records the source repo.
- **Runner**: a pinned llama.cpp `b12900` build for macOS arm64, downloaded by
  **Install runner** (17 MB) from github.com/ggml-org/llama.cpp releases into
  `~/Library/Application Support/HOOD/engine/`. Loading a model spawns
  `llama-server` on a free loopback port with `-c 4096 -ngl 99 --no-webui`;
  Unload kills it. Chat sends the last 12 messages to that server and streams the
  reply token by token (chunked `text/event-stream`, max 512 new tokens). **Stop**
  cancels an in-flight reply, including while the prompt is still being
  processed: the partial answer stays with a “stopped” note and Send comes back,
  ready for the next turn.

Honest scope: only single-file **GGUF** is runnable — safetensors, MLX, GPTQ and
AWQ repos are not. Sharded `-00001-of-0000N` GGUFs are filtered out (one file per
model), gated repos need a token HOOD does not collect, `mmproj`/vision
projectors are not downloaded, one model is loaded at a time, and the runner URL
is Apple Silicon only. Integrity is HTTPS only, with no separate checksum.

The pinned llama.cpp build cannot abort a prompt batch it has already started;
HOOD stops the stream immediately and retries the next turn while that slot
finishes unwinding, so a stopped prefill can delay the following reply briefly.

## Headless model session

A running server (`hood --headless --port 8812`) is also a small model session
API, and the `hood` binary doubles as its terminal client. Every command is just
a call to the loopback routes, so another agent can drive the same session.

```sh
hood models                                  # id · quant · size · fit, * = loaded
hood load Qwen__Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf
hood chat "Explain what a tensor is in one sentence."
hood export Qwen__Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf
hood unload
```

`hood chat` streams tokens to stdout as they arrive. `hood export` saves a copy
under `~/Library/Application Support/HOOD/exports/<owner>__<repo>/<file>` and
prints the path; the Installed cards have the same **Save copy** action. The
routes are plain HTTP when a script would rather use curl:

```sh
curl -s 127.0.0.1:8812/api/hub/library
curl -s -X POST 127.0.0.1:8812/api/hub/load -H 'content-type: application/json' -d '{"id":"…"}'
curl -sN -X POST 127.0.0.1:8812/api/hub/chat/stream -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}]}'
curl -s -X POST 127.0.0.1:8812/api/hub/export -H 'content-type: application/json' -d '{"id":"…"}'
```

These routes are unauthenticated by design and bind `127.0.0.1` only.

## Edit lifecycle

1. `WeightTxn::begin` on the current `Arc` graph (copy-on-write, live store untouched).
2. Each op writes into the staged store; version conflicts and shape mismatches fail here.
3. `safety()` checks NaN/Inf and the per-tensor L2 guard.
4. The probe gate runs every probe on the candidate:
   - `SetSlice` / `AddDelta` use the **drift** gate: max logit delta must stay inside the probe tolerance.
   - `UpsertEntry` / `ToggleHook` use the **health** gate: finite logits and real tokens, with drift recorded, because those edits intentionally change behaviour.
5. Pass → commit (new version, baseline moves, lineage entry). Fail → discard; the committed store, baseline and outputs are untouched.
6. `undo()` restores the previous `Arc` store and its baseline.

## Demo model

No pretrained weights are available offline, so `models/kitchen.json` describes a
deterministic splitmix64 model that genuinely executes: embedding, RMSNorm,
token-keyed associative table, gated recurrent cell, top-1 sparse experts, two
guard hooks, readout. Weights are `f32`; checkpoints write a raw little-endian
`weights.bin` plus `index.json`, which is the loader shape for real blobs.

Good first edits:
- `cell.value`, slice `0..4`, values `0.05, -0.05, 0.05, -0.05` → commits, drift ≈ 0.001.
- the same slice with `50, 50, 50, 50` → blocked by the norm guard (L2 100.2 > 64).
- the same slice with `10, -10, 10, -10` → rejected by the probe gate (drift ≈ 0.038 > 0.02).
- `out.b` is all zeros; writing 12 finite values is a drift edit on the readout bias.

## Tests

```sh
cargo test -p wsp-core        # 15  store, patches, NaN/Inf, rollback, sessions
cargo test -p wsp-backend     # 6   reference vs tiled parity, tile sizes, threads, recurrent state
cargo test -p wsp-backend --features gpu   # 7  the six above + wgpu-vs-CPU prompt parity
cargo test -p wsp-runtime     # 13  lifecycle, commit/reject, hooks, tables, checkpoints, rollback
cargo test -p wsp-ui          # 8   HTTP surface: state, tensor, apply accept/reject, rollback, hook, checkpoint
cargo test --workspace
```

The UI tests exercise the same flows the browser does, so a UI or API regression
fails without a browser.

## Verification limits

- Visual review was done in Chromium against the same files WKWebView loads; the
  native window itself cannot be captured by the agent's tools.
- The demo model is synthetic and small. Numbers shown are real engine output.
- GPU: `--features gpu` runs projections through a WGSL matvec dispatched on the
  Metal adapter (`backend wgpu · Apple M1 · wgpu` in the UI). The parity test
  compares GPU and CPU on the full three-token prompt. It allocates and maps
  buffers per matvec, so it is a correctness backend, not a fast one: ~15.5 ms for
  the three-token prompt versus ~2 ms on the tiled CPU at this model size.