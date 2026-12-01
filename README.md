<div align="center">
  <img src="docs/ui-loop/r9-final-1280.png" alt="HOOD workbench showing Weights, Edit, and Check panes with a staged tensor edit" width="100%">
</div>

<h1 align="center">HOOD</h1>

<p align="center"><strong>Weight-space surgery for small language models.</strong><br>
Stage a tensor edit. Prove it against a baseline. Commit only what survives.</p>

<p align="center">
  <img alt="Rust 1.87+" src="https://img.shields.io/badge/rust-1.87%2B-b7410e?logo=rust&logoColor=white">
  <img alt="macOS Apple Silicon" src="https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-000000?logo=apple&logoColor=white">
  <img alt="MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue">
  <img alt="Research instrument" src="https://img.shields.io/badge/status-research%20instrument-d9a05b">
</p>

HOOD is a local-first workbench for editing model weights directly. Every change
is a transaction: stage a tensor patch, run a safety guard and behavioural probes
against a fixed baseline, then commit or discard it. The same binary also includes
a Models library for discovering, downloading, and chatting with GGUF models
through llama.cpp.

It is built for experiments where "the model changed" needs evidence, not a vibe.
The core engine stays offline; the only network-facing features are the optional
Hugging Face browser and runner download.

## Quick start

**Requirements:** macOS on Apple Silicon, Rust 1.87+ and the Xcode command-line
tools. The llama.cpp runner is macOS arm64 only; the workbench itself is tested
there.

```sh
git clone https://github.com/gamerey43/hood.git
cd hood

cargo run -p wsp-ui --features gpu   # native WebKit window, wgpu/Metal
cargo run -p wsp-ui                  # native window, tiled CPU
cargo run -p wsp-ui -- --headless --port 8811
```

Then open <http://127.0.0.1:8811> if you started it headless. The included
`models/kitchen.json` demo model means the workbench works on first launch with
no downloads. The GGUF runner and model files are installed separately from the
**Models** panel.

`--checkpoints <dir>` sets where **Save checkpoint** writes (default
`./checkpoints`). The server binds loopback only. The UI is embedded in the
binary; there is no bundler, CDN, or frontend build step.

## What the workbench does

| Pane | Question it answers | What is there |
| --- | --- | --- |
| **Weights** | What does the model hold? | Tensor list, selected tensor statistics and heatmap, model shape, tolerance, memory, hooks, checkpoints |
| **Edit** | What changes, and can I undo it? | Replace / Add / Memory / Hook operations, slice validation, old → new preview, patch JSON, history, pinned Apply / Undo |
| **Check** | Did it pass, and what moved? | Safety status, verdict, per-probe drift, candidate tokens, prompt runner, vocabulary |
| **Status bar** | What do I do next? | One plain-language sentence, memory use, shortcuts |

States are designed rather than defaulted: loading skeletons, boot errors with a
cause and retry, pending apply, safety blocks, probe rejections, saved edits, and
undo. Colour is never the only signal — pass, fail, and warning states also differ
in text, border, and background.

Below 1100 px the panes stack (Weights → Edit → Check). At 1100 px and wider the
three-pane workbench stays fixed. The native window opens at 1440×900 with a
1120×700 minimum.

## The edit lifecycle

1. `WeightTxn::begin` takes a copy-on-write view of the current graph. The live
   store is untouched.
2. Each operation writes into the staged store. Shape mismatches and version
   conflicts fail before anything is applied.
3. The safety guard checks every candidate for NaN/Inf and the per-tensor L2
   limit.
4. The probe gate evaluates the candidate against the committed baseline:

   | Gate | Used by | Rule |
   | --- | --- | --- |
   | **Drift** | `SetSlice`, `AddDelta` | Maximum logit delta must stay inside each probe's tolerance. |
   | **Health** | `UpsertEntry`, `ToggleHook` | Logits must be finite and produce real tokens; drift is recorded but does not reject, because these edits intentionally change behaviour. |

5. A passing candidate becomes the new committed store, baseline, and lineage
   entry. A failing candidate is discarded; the committed weights and outputs do
   not move.
6. **Undo** restores the previous store and its baseline.

The demo model is deterministic and synthetic — a splitmix64 embedding, RMSNorm,
token-keyed associative memory, gated recurrent cell, sparse experts, two guard
hooks, and a readout. It genuinely executes: the numbers in the UI are engine
output, not fixtures. The manifest defines its tensors, probes, and hooks.

A good first edit is `cell.value`, slice `0..4`, values
`0.05, -0.05, 0.05, -0.05` — it commits with a small drift. The same slice with
`50, 50, 50, 50` is blocked by the L2 guard; `10, -10, 10, -10` is rejected by
the probe gate.

## Why this is different

HOOD's primitives are not new. Model editing, activation steering, local GGUF
runners, model merging, and evaluation harnesses are mature, and HOOD borrows
from the same toolbox. The difference is the arrangement: a small, inspectable
model whose weights are edited as a transaction, with the test gate attached to
the commit instead of left as a separate notebook step.

At the time of writing (December 2026), the closest tools fall into six groups:

| Tool or category | What it already does well | Where HOOD is different |
| --- | --- | --- |
| **[NeuronDump](https://github.com/aymen94/NeuronDump)** | The nearest all-in-one neighbour: local GGUF inspection, live scale/zero/steer/patch edits, undo/redo, snapshots, baseline-vs-edited comparison, and baking edits into a new GGUF. | NeuronDump is a GGUF inspection and ablation tool built around an overlay and a forward pass; its safety verdicts are structural, and its durable output is a new model file. HOOD commits edits in its own weight store, gates each commit on a fixed probe suite, and keeps version and lineage history. |
| **[EasyEdit](https://github.com/zjunlp/EasyEdit)** (ROME, MEMIT, MEND, …) | A research framework for knowledge editing and steering across large models, with reliability, locality and generalisation metrics. | EasyEdit is a Python research pipeline, not a local instrument; rollback is method-specific, and its evaluation is a research suite rather than a per-edit commit gate. HOOD deliberately works at a smaller, lower level: tensors, memory entries and hooks. |
| **[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)** / **[nnsight](https://nnsight.net/)** | Mechanistic interpretability and temporary or persistent activation interventions. | These tools intervene on activations or replay hooks; they do not manage a durable weight store with transactional commit, lineage and probe-gated rollback. |
| **[mergekit](https://github.com/arcee-ai/mergekit)** / **[PEFT](https://huggingface.co/docs/peft)** | Weight-space merging and parameter-efficient adapters for real models. | These are offline model transformations or training workflows; there is no interactive “stage one edit, inspect its effect, then commit or discard” loop. |
| **[LM Studio](https://lmstudio.ai/) / [Ollama](https://ollama.com/) / [llama.cpp](https://github.com/ggml-org/llama.cpp)** | Local GGUF discovery, downloads, inference and chat. | They run models; they do not expose a weight-editing workflow. HOOD uses llama.cpp for chat but keeps editing in its own engine. |
| **[Inspect](https://inspect.aisi.org.uk/) / [promptfoo](https://www.promptfoo.dev/) / [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)** | Serious evaluation, regression testing and CI gates for model outputs. | They evaluate prompts and systems; they do not stage or commit weight changes. HOOD's probes are intentionally narrow edit gates, not a benchmark suite. |

The honest boundary: **HOOD does not invent a better model-editing algorithm,
and it is not a general-purpose editor for arbitrary GGUF or Hugging Face
models.** It is a local workbench for one inspectable model, designed to make
simple weight, memory and hook edits feel like a transaction instead of a
notebook experiment. If you need knowledge editing on a 7B transformer, use
EasyEdit or its underlying methods. If you need to inspect, ablate or slim a
GGUF, NeuronDump is closer to that job. If you need production inference, use
llama.cpp or a runner built on it. HOOD is for the moment before those tools:
changing a small model deliberately, seeing what moved, and being able to put it
back.

## Models and local chat

The **Models** panel is a small, local model library:

- **Discover** searches Hugging Face for text GGUF repositories, then reads file
  sizes and quantisation labels. You can also paste an `owner/repo` id directly.
- **Fit** estimates whether a quantisation will run on this Mac. A quant is
  **Runs well** when `0.70 × RAM − file size ≥ 1.5 GB`, **Tight fit** with at
  least 0.4 GB headroom, and **Too large** otherwise. This is a heuristic, not a
  benchmark.
- **Download** streams into
  `~/Library/Application Support/HOOD/models/<owner>__<repo>/`, writes to
  `.part`, and renames only on completion.
- **Runner** installs a pinned llama.cpp `b12900` macOS arm64 build (17 MB) from
  the official GitHub release. Loading a model starts `llama-server` on a free
  loopback port with a 4096-token context.
- **Chat** sends the last 12 messages, streams tokens into the transcript, and
  caps replies at 512 new tokens. **Stop** cancels an in-flight reply, including
  during prompt prefill; llama.cpp may finish its current prompt batch in the
  background before the next turn starts.

Model support is deliberately narrow: single-file GGUF only. Sharded
`-00001-of-0000N` files, safetensors, MLX, GPTQ, AWQ, vision projectors, and
gated repositories are not supported. One model is loaded at a time. Model
integrity relies on HTTPS; there is no separate checksum.

## Headless session

A running server is also a small local inference API, and the `hood` binary is
its client:

```sh
hood models
hood load Qwen__Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf
hood chat "Explain what a tensor is in one sentence."
hood export Qwen__Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf
hood unload
```

`hood chat` streams tokens to stdout. `hood export` copies a model to
`~/Library/Application Support/HOOD/exports/` and prints the path. The routes are
plain HTTP for scripts and agents:

```sh
curl -s 127.0.0.1:8811/api/hub/library
curl -s -X POST 127.0.0.1:8811/api/hub/load \
  -H 'content-type: application/json' -d '{"id":"…"}'
curl -sN -X POST 127.0.0.1:8811/api/hub/chat/stream \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}]}'
```

These routes are unauthenticated by design. Keep the server on `127.0.0.1` and do
not expose it to a network.

## Architecture

```
crates/
  wsp-core      weight store, copy-on-write transactions, graph IR,
                safety guard, probe gate, sessions
  wsp-backend   tiled CPU kernels, optional wgpu/Metal kernels,
                execution plans, reference interpreter
  wsp-runtime   engine lifecycle, lineage, checkpoints, telemetry,
                workbench state
  wsp-ui        loopback HTTP API, embedded UI, native WebKit shell,
                hub.rs (Hugging Face + llama.cpp), client.rs (hood CLI)
models/
  kitchen.json  deterministic demo model
docs/ui-loop/   design log, review screenshots, UI audit script
```

```
Browser / native WebKit
          │ HTTP on 127.0.0.1
          ▼
       wsp-ui ──────────────► wsp-runtime
          │                       │
          │                       ├── wsp-core
          │                       └── wsp-backend (CPU / wgpu)
          │
          └── hub.rs ───────────► llama-server (GGUF chat)
```

The UI assets are embedded with `include_bytes!` and served by `wsp-ui`; the
native shell is `wry` + `tao`. The core engine has no network dependency.

## Tests

```sh
cargo test --workspace
cargo test -p wsp-backend --features gpu
```

The workspace currently passes **45 tests**: store and transaction semantics,
NaN/Inf and rollback behaviour, CPU/GPU parity, engine lifecycle and checkpoints,
and the HTTP surface the UI uses. The UI tests drive the same routes as the
browser, so a UI/API regression fails without a browser.

## Design boundaries

- **This is a research instrument, not a production inference server.** It edits
  a small synthetic model; it does not train, fine-tune, or serve a foundation
  model.
- **Edits are local and reversible.** The supported operations are tensor slices,
  memory entries, and guard-hook toggles — not architecture changes.
- **The runner is macOS arm64 only.** Windows and Linux are not supported for
  local GGUF chat. The workbench's desktop shell is macOS-tested.
- **No authentication.** The HTTP API and UI bind loopback by default. Do not
  expose them through a tunnel, reverse proxy, or `0.0.0.0`.
- **GPU is a correctness backend, not a speed backend.** The wgpu path allocates
  and maps buffers per matvec; at this model size it is slower than the tiled CPU
  path.
- **The pinned llama.cpp build cannot abort a prompt batch already in progress.**
  HOOD stops the stream immediately and retries the next turn while the slot
  finishes unwinding.
- **Integrity is HTTPS only.** There is no separate checksum or signature check
  for downloaded runners or models.

## Documentation

- [UI design log](docs/ui-loop/log.md) — the decisions, states, and review rounds
  behind the workbench.
- [Demo model manifest](models/kitchen.json) — tensors, probes, hooks, tolerance.
- [Strategy and roadmap](docs/strategy/README.md) — ranked next steps, version history, and the weight-space bets.

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

## Acknowledgements

HOOD stands on [llama.cpp](https://github.com/ggml-org/llama.cpp) for local GGUF
inference, [Hugging Face](https://huggingface.co) for model discovery,
[wgpu](https://wgpu.rs) for the optional Metal backend, and
[wry](https://github.com/tauri-apps/wry) / [tao](https://github.com/tauri-apps/tao)
for the native shell.
