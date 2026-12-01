# Version history and release policy

Status: factual history plus proposed release policy · Last verified: 2026-12-01

HOOD is at source version `0.1.0`. There are no tags, GitHub Releases, or CI
workflows yet. This page separates what has actually shipped from what is being
proposed, so the roadmap cannot be mistaken for release history.

## Current release state

| Field | Value |
| --- | --- |
| Workspace version | `0.1.0` (`Cargo.toml`) |
| Git tags | none |
| GitHub Releases | none |
| CI / release workflow | none |
| License | MIT OR Apache-2.0 |
| Platform tested | macOS on Apple Silicon |
| Public repository | <https://github.com/gamerey43/hood> |
| Last full test run | 45 workspace tests passed, before README-only commits |
| Distribution | build from source with Cargo |

`0.1.0` is a source version, not a published release. Do not describe HOOD as
“released” or “v0.1.0” in a listing until a tag and downloadable artifact exist.

## Capability history

These are source milestones, not semver releases.

| Commit | Milestone | Why it matters |
| --- | --- | --- |
| `3d81082` | Imported the weight-space workbench | Established the core engine, COW weight store, safety guard, probe gate, and three-pane UI. |
| `fdf89eb` | Added the local GGUF model library | Hugging Face discovery, fit estimates, downloads, runner installation, and llama.cpp loading. |
| `de45bbb` | Added streaming local chat | Proved the binary can run a real local model, not only the synthetic demo. |
| `cafe01b` | Added model export and the headless session client | Made the loopback session usable from scripts and agents via `hood chat` / `hood export`. |
| `cfeeef8` | Added Stop | Gave chat cancellation a user-facing control and preserved partial replies. |
| `cc00ff8` | Simplified cancellation plumbing | Removed duplicate state while keeping Stop/Send behaviour. |
| `7e9c892` | Interrupted reads during prompt prefill | Stop now takes effect before the first token, with a documented llama.cpp slot-release limitation. |
| `2bf16a0` | Published the standalone public repository | Separated HOOD from the products workspace and preserved the filtered history. |
| `5a30a9a` | Clarified the demo model and first edits | Made the synthetic demo and its commit/guard/reject paths legible to new readers. |
| `301f7cc` | Added the “Why this is different” comparison | Made the nearest tools and HOOD's honest boundary explicit. |

## What is still missing from a real release

- No version tag, changelog, or downloadable artifact.
- No automated CI, so the public repository does not prove its own test state.
- No signed or notarized macOS application; the current path is `cargo run`.
- No checksums or signatures for the llama.cpp runner and downloaded models.
- No compatibility matrix beyond the tested Mac and the demo model.
- No external case studies or independent benchmark reruns.
- No stable patch-format or API compatibility promise.

## Versioning policy

Use semantic versioning once releases begin:

- **Patch** (`0.1.x`): documentation, fixes, and compatible internal changes.
- **Minor** (`0.x.0`): new editing operations, model adapters, or API surface.
  The patch format and API may still change.
- **Major** (`1.0.0` and later): stable edit semantics, patch schema, and public
  API with a documented deprecation policy.

During `0.x`, every minor release may change the patch schema. Any change to the
meaning of a committed edit, gate result, or checkpoint must be called out in
the release notes.

## Proposed release gates

These are plans, not shipped versions.

### `v0.2.0` — Proof

Required before the tag:

- A reproducible benchmark/evidence pack with raw results and known failures.
- One real-model editing path, with its supported operations documented.
- macOS CI that runs the workspace tests and produces an installable artifact.
- A changelog and a README link to the benchmark and compatibility matrix.

Exit criterion: an outside engineer can clone, run the benchmark, and get the
published result without private instructions.

### `v0.3.0` — Workflow

- Typed patch format with import/export and deterministic replay.
- A documented CLI or SDK path for proposing, reviewing, and committing edits.
- At least one reusable probe pack beyond the demo model.
- External case studies from at least three users.

Exit criterion: a user can complete an edit–test–commit loop on a real model
without editing HOOD's source.

### `v0.4.0` — Collaboration

Only after the workflow release has real users:

- Review/approval and audit history for proposed edits.
- Team-safe local sessions and exportable evidence reports.
- A clear separation between free local use and paid team/certification features.

Exit criterion: a team can review an edit without sharing a screen.

### `v1.0.0` — Credible

- Stable patch schema and public API.
- At least two real model families with documented support.
- Reproducible benchmark results and external reruns.
- Security policy, supply-chain verification, and a release process.
- A named ICP and at least one paid or formally committed design partner.

## Release checklist

Every tagged release should include:

1. Passing CI on the supported macOS version.
2. `cargo test --workspace` and the benchmark command in the release notes.
3. A changelog entry with breaking changes and known limitations.
4. SHA-256 checksums for binaries and downloaded runners.
5. A link to the exact commit and the benchmark artifacts.
6. Updated compatibility and security notes.
7. A rollback instruction for the previous release.

## Changelog policy

There is no `CHANGELOG.md` yet. Create it with the first tag. Keep it curated:
user-visible capabilities, fixes, schema changes, security notes, and known
limitations. Do not dump commit subjects into it.
