# HOOD workbench — UI iteration log

Each round: change → serve → screenshot → DOM/contrast audit → drive the flow →
list the worst defects → fix. Evidence lives beside this file. The audit helper is
`audit.js` (run its body through the browser's evaluate channel; it returns JSON for
overflow, contrast, small text, unlabeled controls, small targets, clipped content
and blank canvases).

## R0 — Structure

Built the three-pane shell and bound it to `/api/state`: model + tensor tree,
tensor detail, memory table, hooks, patch form with four modalities, canonical
JSON, lineage, safety card, probe list, inference, status bar.

Gate result: every pane showed live engine values (v1, 10 tensors, 256-value
tensor, 12-entry table, 1 active hook, 3 probes with baseline tokens). At 1280×800
`document.scrollWidth === innerWidth`, panes 268/800/372, status bar at y=766.

Defects found: empty Eval console on load, JSON preview taller than the form,
Apply button below the fold, default slice/value count disagreed (`all` + 4
values), tensor heatmap defaulted to the all-zero bias.

Fixes: probe baseline added to `WorkbenchState` so the console is populated at
load; tensor-aware default slice; action bar pinned to the bottom of the patch
pane; JSON preview capped at 112 px with dark scrollbars; default selection moved
to `cell.value`.

## R1 — Visual language

Committed to the tokens in `styles.css`: graphite steps (`#0B0C0E` → `#17191E`),
hairlines instead of shadows, one copper action accent, teal for readout/live
data, pass/fail/warn reserved. 13 px body, 12 px uppercase labels, mono for every
number, shape, version and address; 8 px rhythm; 30 px controls.

Gate result: contrast sweep over text nodes against their effective background —
zero nodes below 4.5:1 (large text 3:1). Zero text nodes under 12 px after raising
keyboard hints to 12 px. No horizontal overflow; no clipped row names, panel
heads, stats or captions at 1280.

Defects fixed this round: top bar wrapped once the version chip text grew
(`.chips` now shrinks, secondary chips hide below 1400); stat labels truncated
(`WIDTH / VOCAB` → `DIM / VOCAB / TOL`); caption collisions (shortened labels);
stray light scrollbars (WebKit + Firefox thin scrollbar styling).

## R2 — States

Captured: idle/armed, pending apply, committed, rejected by the probe gate,
blocked by the safety guard, boot error. The rejected state was produced with a
real `10 × ±1` edit on the same slice (drift 0.038 > 0.02); the blocked state with
`50 × ±1` (candidate L2 100.2 > 64).

Gate result: every state carries a cause and a next action; the boot error names
the API and the restart command; pending disables Rollback and labels the button
`Verifying…`; rejected names the failing probes and their drift; blocked states
that the candidate never reached the probes. The layout does not jump between
skeleton and data because the skeleton matches the pane geometry.

Defects fixed: stale eval report shown under a safety block (engine now clears
`last_eval` when the safety guard rejects; the console is outcome-driven); verdict
copy duplicated the regression list; "idle" header count while blocked.

## R3 — Information design

Tensor heatmap (signed teal/amber, all-zero handled), value-distribution
histogram, readout logits sparkline, latency history bars, per-probe drift bar
with a tolerance marker, staged old → new table for the addressed slice, lineage
timeline, backend/plan chips.

Gate result: canvases non-blank (painted-alpha sample counts 2016 / 1059 / 95 in
the idle state), values legible at 100% zoom, no truncated numbers after the stat
padding pass, red states seen with a real rejection rather than a mock.

Defects fixed: histogram rendered "no values loaded" while the caption showed real
min/max (async `loadValues` now re-renders); staged diff showed `—` for the old
value for the same reason; single-run latency chart was one full-width bar
(bars now cap at 26 px); probe token ids shown instead of labels in report rows.

## R4 — Interaction and keyboard

Scripted click-through over the live API: default slice applies and commits (v2,
drift 0.001); `50` is blocked by the norm guard; `10` is rejected by the probe
gate; `⌘Z` (keydown with meta) rolls back to v1 and restores the tensor version;
`Run inference` on `1 2 3` returns `done · simmer · done`, a logits line and a
latency bar; hook switches go through the health gate.

Gate result: focus ring is a 2 px copper outline at 8:1 on graphite; controls are
30 px tall; inline validation reports slice/value mismatches before the request;
pending state visible; zero app console errors.

Limits: the browser's real pointer channel did not deliver clicks to the rebuilt
tab during this session (element hit-testing and the delegated handler were both
correct), so the click-through used dispatched DOM events and keydowns. This is
still the app's own event path, but it is not a substitute for a human click pass.

## R5 — Responsiveness

| Viewport | panes | doc width | overflow | status bar |
| --- | --- | --- | --- | --- |
| 1024×700 | 236 / 458 / 330 | 1024 | none | bottom, 34 px |
| 1280×800 | 268 / 800 / 372 | 1280 | none | bottom, 34 px |
| 1440×900 | 268 / 800 / 372 | 1440 | none | bottom, 34 px |
| 1728×1117 | 268 / 1088 / 372 | 1728 | none | bottom, 34 px |

Panes scroll independently; the patch action bar stays visible at every size;
below 1240 px the pane hints, brand subtitle and per-row L2 hide rather than
truncate.

## R6 — Final QA

- `cargo test -p wsp-core` 15/15, `wsp-backend` 6/6 (`7/7` with `--features gpu`),
  `wsp-runtime` 13/13 (also with `--features gpu`), `wsp-ui` 8/8.
- `cargo build -p wsp-ui` (native `wry`/`tao` shell) succeeds; the binary starts a
  window and serves `127.0.0.1:<port>` (health verified).
- GPU path verified through the running API, not just the unit test:
  `/api/state` reports `backend wgpu`, device `Apple M1 · wgpu`, kind
  `unifiedgpu`; `/api/infer` on `1 2 3` returns the same tokens as the CPU path
  (`done · simmer · done`) with matched logits inside the parity tolerance.
- Audit at 1024, 1280, 1440, 1728: no overflow, no text below 12 px, no contrast
  failures, no clipped row names or panel heads.

Screenshots:
`r1-layout-1280.png`, `r2-craft-1280.png`, `r3-idle-tuned.png`,
`r3-committed.png`, `r4-safety-block.png`, `r4-eval-reject.png`,
`r4-inference.png`, `r5-1024-final.png`, `r6-final-idle.png`,
`r6-1440x900.png`, `r6-pending-apply.png`, `r6-error-final.png`.

## R7 — calm pass (human-first)

Feedback: "it works but … it's not human friendly … make it less busy." The
instrument had one readout too many in every pane. This pass removes duplicates
and hides the reference material until asked for; no engine or API change.

Removed
- Inspector: model stat block, min/max/mean/zeros/bad grid, distribution
  histogram, per-row shape/L2/version, memory-entry dump, always-on hook
  descriptions and checkpoint section.
- Top bar: layout, tile, thread count and unified-memory chips.
- Edit: always-on canonical JSON and lineage panel; validation is now one quiet
  line under the form.
- Check: NaN/Inf/L2 table, per-check drift bars, in/base/cand triple, latency
  history chart, always-on vocabulary.
- Status bar: step, hooks, tensor count and gate counters.

Instead
- Panes are **Weights / Edit / Check** with plain-language hints.
- One selected weight: min, max, norm and the heatmap. Model facts, memory
  tables, guard hooks and checkpoint sit behind "Model, memory & guard hooks".
- "What changes" keeps the old → new table (five rows max) and says
  "These values are already saved" instead of a no-op 0.05 → 0.05 diff.
- Gate copy is Saved / Rejected / Blocked / Not run, "N of M checks passed", one
  Δ + candidate line per check, and a failure sentence built from the failing
  checks ("sear-basic moved 0.022 (limit 0.02) … Nothing was saved.").
- Status bar says what just happened or what to do next.
- Disclosures (JSON, history, vocabulary, model extras) are quiet rows and keep
  their open state across re-renders.

Verified after the rewrite
- Apply → **Saved v2**, 3 of 3 checks, 59.5 ms; "What changes" shows the
  already-saved line; History · 2 (baseline + edit).
- 10× edit → **Rejected**, 1 of 3 checks; banner names the two failing checks
  and the limit; committed store stays v2.
- Undo → v1, banner "Back to v1 — the edit is gone.", chip "undone".
- Audit at 1280×800: `docW == vw` (1280), panes 267/639/372 with no horizontal
  scroll, no text below 12 px, no contrast below 4.5, no clipped labels.
- `cargo test --workspace`: 42/42, unchanged.

Screenshots: `r9-final-1280.png` (idle), `r9-saved-1280.png` (saved),
`r9-rejected-1280.png` (rejected).

## R8 — narrow layout

The fixed 236–268 px / flexible / 330–372 px grid overflowed below roughly
1100 px (the browser side panel sits near 475 px).

Change (all inside `@media (max-width: 1100px)`, desktop rules untouched)
- The grid becomes a block: Weights, then Edit, then Check, each full width.
- The document scrolls vertically; panes no longer clip their own content.
- Apply / Undo stick to the bottom of the Edit pane while it scrolls.
- The top bar clips instead of widening the page; below 560 px one chip is
  dropped and form field rows go single-column; below 480 px the version label
  is dropped.

Measured with the page at each width
- 475: `docW 464 == viewport minus scrollbar`, panes stacked at y 48 / 664 /
  1478, widths 464, sticky Apply at 751–800 while scrolled, edit tabs 436 wide,
  zero overflowing descendants.
- 900: `docW 889`, panes stacked, page height 2061.
- 1100: `docW 1089`, stacked.
- 1101: three columns `236 / 535 / 330`, page height 800 — desktop layout intact.
- 1280: `268 / 640 / 372`, no page scroll, body overflow hidden.

Limit: the native window has a 1120 px minimum, so only the browser panel ever
uses stacked mode; it was verified by measurement and screenshot, not by using
every control at that width.

Screenshots: `r10-narrow-475.png`, `r10-narrow-edit-475.png`.

## R9 — local model library (GGUF)

Goal: browse Hugging Face the way LM Studio does, show only what this 8 GB M1
can run, download, load and chat — without turning the weight lab into a chat
app.

What was added
- `wsp-ui/src/hub.rs`: Hugging Face search + repo file list (sizes, quant labels,
  recommended quant), RAM fit, download jobs with progress/cancel, library scan,
  delete, pinned llama.cpp runner install, `llama-server` lifecycle, chat proxy.
- Routes: `/api/hub/{system,search,files,download,jobs,cancel,library,remove,load,unload,chat/stream}`
  and `POST /api/hub/engine/install`. Requests are now served on short-lived
  threads so a Hugging Face call cannot block the instrument.
- UI: **Models** button opens a full-screen library with Discover (search, repo
  file list, only runnable repos shown) and Installed (load/unload/delete,
  chat). Responsive like the rest: stacked columns below 1100 px.
- Data lives in `~/Library/Application Support/HOOD/` (engine + models), outside
  the repo. The core engine still makes no network calls.

Fit rule: `0.70·RAM − size ≥ 1.5 GB` → Runs well; `≥ 0.4 GB` → Tight fit; else
Too large. Only root-level, weights-only GGUF files count (mmproj, MTP, LoRA,
adapters, tokenizer blobs, patch folders and shard pieces are ignored), so a 27B
repo's projector cannot masquerade as a runnable model.

Verified end to end on this Mac (8 GB M1)
- Runner install from scratch: removed the engine folder, `POST /engine/install`
  fetched the 17 MB `llama-b12900` archive, `llama-server --version` reports
  build 12900.
- Search/list: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` lists 9 quants, 415 MB–1.27 GB,
  Q4_K_M marked recommended and already downloaded.
- Download: Q2_K 415 MB streamed to `.part` with live percent, cancel removed the
  partial file, a second run completed, renamed the file, wrote the sidecar and
  appeared in the library.
- Load + chat: Q4_K_M loaded via `llama-server` on loopback, replied
  “Hello, I'm Qwen, a sentient AI created by Alibaba Cloud…” to an introduction
  prompt; ~8.5 tok/s including a cold Metal shader compile.
- Delete removed the Q2_K file, sidecar and library row; Unload kills the child.
- Narrow overlay at 475 px: single column, `docW == vw`, no overflowing children.
- `cargo test --workspace`: 42/42 (no core/engine changes).

Screenshots: `r11-models-1280.png` (discover + quants), `r11-final-chat.png`
(installed + local chat), `r11-narrow-475.png`.

## R10 — token streaming in local chat

A 0.5B model answers in a couple of seconds, but a larger one takes long enough
that a single reply at the end reads as a hang. Chat now paints each token.

- `POST /api/hub/chat/stream` opens llama.cpp's own SSE stream (`stream: true`),
  relays it byte-for-byte through a channel-backed `Read` into a chunked
  `text/event-stream` response, and closes when the model stops.
- The browser reads the body with `fetch`/`ReadableStream`, parses `data:` events,
  appends `choices[0].delta.content` to the live assistant bubble (with a blinking
  caret), and scrolls as text arrives. Transient re-renders keep partial text
  because the message object is updated per token.
- Fixed while testing: the request history was built before pushing the current
  prompt, so every message after the first went out without the user turn and
  could return an empty reply.

Verified on the 8 GB M1 with Qwen2.5-0.5B Q4_K_M: 133-token reply arrived over
0.40 → 2.76 s (`read1` arrivals, not one buffered blob); in the UI the answer grew
0 → 399 → 881 → 1,280 characters while the caret ran, then settled with Send
re-enabled and a coherent ending. `cargo test --workspace`: 42/42.

Screenshot: `r12-streaming.png`.

## R11 — hub pass: one obvious path

After living with the hub, the parts that existed for hypothetical cases were
doing more harm than the code they saved. `hub.rs` dropped from 928 to 789 lines
and the overlay lost its fit toggle, per-card spinner state and duplicate error
card.

- Removed the non-streaming `/api/hub/chat` route and `Hub::chat`; streaming is
  the only chat path. `max_tokens` is now a constant (512) instead of a parameter
  threaded through two layers.
- Removed the download `size` parameter: progress comes from `Content-Length`,
  which Hugging Face always sends. `run_download` takes four arguments instead of
  seven and derives its paths from the job.
- Finished downloads delete their job row, so the strip only shows live work and
  errors; cancelled partials disappear instead of lingering as “cancelled”.
- Removed response fields nobody read (`likes`, `tags`, `updated`, `arch`,
  `platform`, `models_dir`, `model_count`, engine `path`, `modified`) and the
  helper `trim_tags`. Files now carry their library `id`, so the client no longer
  rebuilds the path by hand.
- Removed the “Only models that fit this Mac” toggle: fitting is the point, so
  Discover always hides repos with no runnable quant. Cards appear as their size
  checks complete instead of showing a “checking…” badge per card.
- Reduced the auxiliary-file blacklist from 13 name fragments to the 7 that
  actually catch the cases seen (shards, projectors, MTP, LoRA, adapters, patch
  files, embedding models); the size floor covers stray small blobs.
- `unknown` fit disappeared (files are always ≥50 MB and local sizes are real).
  Recommendation is now: `Q4_K_M` if present, else the smallest fitting quant,
  else the smallest file.
- The runner is looked up at its exact installed path; the recursive fallback and
  its `.bak`/`.old` skip are gone.

Re-verified after the pass: search returns 24 repos, Discover shows the 4 that
run here, `Qwen/Qwen2.5-0.5B-Instruct-GGUF` lists 9 quants with Q4_K_M marked
recommended and downloaded; a 415 MB download streamed to 2%, cancelling removed
both the job row and the `.part`, and a second full run completed in ~80 s with
its sidecar and library row (then deleted again); loading Q4_K_M and asking “Say
hello in five words” streamed back “Hello, how may I assist you?”. The overlay still fits at
475 px (`docW == vw`, no overflowing children). `cargo test --workspace`: 42/42.

Screenshots: `r13-hub-simplified.png` (Discover, no toggle), `r13-installed.png`.

## R12 — save a copy + terminal model session

Loading a model was already one click; getting it back out and driving it
without a browser was not.

- `POST /api/hub/export` copies an installed GGUF to
  `~/Library/Application Support/HOOD/exports/<owner>__<repo>/<file>` and returns
  the path; Installed cards gained **Save copy**, which flashes that path.
- `wsp-ui/src/client.rs` makes the binary a client too: `hood models`, `load`,
  `unload`, `export` and a streaming `chat`, all against a running
  `--headless` server (default port 8812, `--port` overrides). `hood chat` prints
  `choices[0].delta.content` as it arrives, so it can be piped.

Verified: `hood models` listed the Qwen Q4_K_M and marked it `*` after
`hood load`; `hood chat "In one short sentence, what are you?"` printed
“I am Qwen, a large language model created by Alibaba Cloud.”; `hood export`
wrote the 491 MB copy and the UI Save copy flashed the same path; the test copy
was removed afterwards. `cargo test --workspace`: 42/42.

Limits: no interactive REPL (each `chat` is one turn), exporting again
overwrites the same copy, and the CLI only talks to loopback.

## R13 — stop a local reply

Streaming made a slow model usable, but a wrong prompt or an over-long answer
still had to finish before the next turn. Chat now has a real Stop.

- `POST /api/hub/chat/stop` flags the active chat; the relay stops on its next
  chunk, drops llama.cpp's response (closing the connection ends generation) and
  finishes the chunked body without an error event. A chat owns one cancel flag;
  `finish_chat` clears it only if no newer reply has taken the slot, and Unload
  stops any reply before killing the runner.
- The chat form renders **Stop** while a reply is streaming and keeps Send
  disabled, so the state is visible rather than a spinner. Stop aborts the
  browser `fetch` via `AbortController` and calls the stop route; the partial
  assistant text stays in the transcript with a small “stopped” note, then Send
  returns once the stream settles. The next turn includes that partial reply.
- Three unit tests cover the idle no-op, the flag/cleanup handshake, and a
  newer reply surviving the previous relay's finish.

Verified on the 8 GB M1 with Qwen2.5-0.5B Q4_K_M: a numbered-list reply was
stopped after 1.5 s — the stream ended 0.15 s later with 15 token events, no
error event, and the partial text (`1…7`) intact; `/api/hub/chat/stop` returned
`stopped: true` during it and `stopped: false` afterwards. The next reply
completed in 0.58 s, so the old generation had really stopped. In Chromium the
Stop button appeared with Send disabled, clicked through to a stopped message
and re-enabled Send; the following “Say hello in three words.” produced
“Hello, how are you?”. `cargo test --workspace`: 45/45.

## R14 — stop during prompt prefill

Stop used to wait for llama.cpp's first byte: the relay was blocked in one
`read`, so the flag was only seen after prefill finished and the first token
arrived. The read is now interruptible.

- Upstream chat reads use a 250 ms per-read timeout. The relay treats
  `WouldBlock`/`TimedOut` as “no token yet”, checks the stop flag, and keeps
  reading; a real read error still surfaces. The old whole-request timeout became
  a 240 s relay deadline so the short read timeout is not overridden.
- A stopped header wait can outlast one read timeout while the previous slot
  unwinds. Those transport timeouts are retried every 200 ms for up to 30 s,
  so the next turn waits for the slot instead of failing with “timed out reading
  response”. Other errors still fail immediately.
- Browser behavior is unchanged: Stop aborts the fetch, the partial reply stays
  with its note, Send returns, and the next turn is accepted.

Verified on the 8 GB M1 with Qwen2.5-0.5B Q4_K_M and a 2,400-word prompt: Stop
was called 1.0 s into prefill; its API call took 0.38 s and the stream ended
0.33 s later with zero token events. The next short reply completed 4.0 s later
with no error, once llama.cpp released the slot. `cargo test --workspace`: 45/45.

Limits: llama.cpp b12900 finishes the prompt batch it has already started, so a
stopped prefill can occupy the slot for a few more seconds; the relay no longer
waits for its first token, and the following turn retries until the slot is free.

## Known gaps (not hidden)

1. **GPU backend is correct but slow.** `GpuBackend` creates, writes, dispatches
   and maps buffers for every matvec. It matches the CPU oracle exactly and runs
   end to end, but the three-token prompt takes ~15.5 ms on the M1 versus ~2 ms on
   the tiled CPU. It is not a performance path yet.
2. The native WKWebView surface was launched but cannot be captured by the agent;
   only the Chromium render of the same files was reviewed.
3. The loading skeleton is implemented (pane-shaped) but was not screenshotted:
   a local server answers too quickly to catch it.
4. The success/rejection toast (bottom-right) covers part of the checks list and
   the action bar for its 5.2 s lifetime. Deliberate placement, but it is an
   occlusion while visible.
5. Values beyond the 2048-value prefetch show `—` as the old value in the staged
   diff; the demo tensors are all smaller than the prefetch.
6. `?state=fail` is a shipped review fixture, not a fault-injection system.
7. Model hub: GGUF only (no safetensors/MLX/GPTQ/AWQ), single-file only (sharded
   quants are hidden), no HF token so gated repos cannot be downloaded, text-only
   (mmproj/vision is not fetched), and the runner is a pinned macOS arm64
   prebuilt fetched over HTTPS without a separate checksum. Chat's Stop now
   interrupts the stream during prefill, but the pinned runner finishes the prompt
   batch it has already started before freeing its slot, so the next turn can wait
   briefly; there is still no token counter.
