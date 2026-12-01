# Strategy and roadmap

Status: proposal · Last updated: 2026-12-01

This folder is the planning record for HOOD's next phase. It is deliberately
separate from the product README.

- [Wellfound profile copy](wellfound-profile.md) — paste-ready profile text.
- [Version history and release policy](version-history.md) — what shipped, what
  is only planned, and the release gates.
- [Ranked roadmap and bets](roadmap.md) — the detailed next steps, strategic
  bets, metrics, and stop rules.

## Position

HOOD is a local-first **weight-space programming workbench**: a model edit is a
transaction that can be staged, checked against a fixed baseline, committed, and
rolled back. The differentiated asset is the loop and its evidence trail, not a
single editing algorithm.

It is not a fine-tuning tool, a model runner with a chat box, or a
general-purpose editor for arbitrary Hugging Face or GGUF models. It is currently
one inspectable demo model with a working local GGUF chat path beside it.

## What is already real

- A working Rust workspace with a copy-on-write weight store, graph IR, safety
  guard, probe gate, lineage, checkpoints, and a native/browser workbench.
- A local GGUF library and chat path through llama.cpp, including a pinned
  runner download and headless CLI/API routes.
- Stop during prompt prefill, with the llama.cpp batch limitation documented.
- 45 workspace tests, screenshots, and a public repository with its history.
- A public README that names the nearest tools and states the boundary honestly.

## What is missing

- No public benchmark or reproducible evidence pack.
- No real-model editing path; the editor still targets the synthetic demo.
- No tag, GitHub Release, CI workflow, changelog, or downloadable artifact.
- No external pilots, case studies, or independent reruns.
- No stable patch schema or agent-facing contract.
- No supply-chain verification for the runner and model downloads.

These are credibility problems before they are feature problems.

## Ranked summary

The detailed case for each move is in [roadmap.md](roadmap.md).

| Rank | Move | Why it ranks here | Effort |
| --- | --- | --- | --- |
| 1 | Reproducible evidence pack | Replaces claims with a result an outsider can rerun. | M |
| 2 | One real-model editing path | Removes the synthetic-demo ceiling without claiming arbitrary support. | L |
| 3 | CI, tag, and release | Makes the project installable and its test state visible. | S–M |
| 4 | Three external pilots | Produces the first independent proof and the first real failures. | M |
| 5 | Technical contract and threat model | Lets an engineer verify the transaction and gate semantics. | M |
| 6 | Typed edit protocol and agent API | Turns the weight-space bet into a reusable primitive. | M–L |
| 7 | Probe packs and certification | Creates a credible paid surface around evidence. | M |
| 8 | Supply-chain hardening | Makes local-first downloads trustworthy. | S–M |
| 9 | Scale and cross-platform | Expands the market only after the core is proven. | L |

## The next 90 days

This is a sequencing proposal, not a commitment.

**Days 0–14 — make the claim testable**

- Define the benchmark and metrics; write the held-out probe set.
- Add macOS CI and a plain `v0.2.0` release path.
- Draft the technical contract; publish it beside the README.

**Days 15–45 — prove one real edit**

- Timebox a real-model adapter spike.
- Publish the first benchmark with failures included.
- Run the first two external pilots and record where the workflow breaks.

**Days 46–90 — turn proof into a protocol**

- Finish three pilots and publish case studies.
- Write the typed patch/agent RFC; get one external implementer.
- Ship one reusable probe pack and a `v0.2.0` release with evidence links.

## Decision gates

**Gate A — evidence before expansion.** Do not build collaboration, cloud, or
paid certification until the benchmark is reproducible, one real-model edit
works, and three external pilots have run.

**Gate B — protocol before SDK 1.0.** Do not promise a stable schema until an
external implementer has built against it and it has survived a breaking
revision.

**Gate C — methodology before certification.** Do not sell a “certified” model
change until the probe methodology has been reviewed outside the project.

## What not to build yet

- Hosted weight storage or multi-tenant inference.
- A general model converter for every architecture and quantisation.
- A marketplace before there is a patch format worth exchanging.
- Collaboration features before external users repeat the single-user loop.
- A larger model runner UI; the GGUF path is already table stakes.

## The bet in one paragraph

If model edits become typed, replayable artifacts with evidence attached, then
HOOD can be the local review-and-commit layer for both humans and agents. The
lucrative surfaces are team review, probe packs, certification, and model-change
provenance—not another chat client. The sequence above is designed to earn the
right to build those surfaces by proving the primitive first.
