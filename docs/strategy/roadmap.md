# Roadmap and bets

Status: proposal · Last updated: 2026-12-01

This document is planning only. No product feature described here is implemented
by adding this file.

## Thesis

The valuable thing is not “a UI that changes tensors.” It is a **safe,
inspectable loop for changing a model and proving what happened**. If that loop
becomes a primitive, it can sit under three large activities:

1. **Human model surgery** — researchers and engineers making deliberate,
   local changes without a training run.
2. **Agentic model maintenance** — AI systems proposing edits at scale while a
   human reviews evidence and approves the commit.
3. **Model QA and certification** — reusable probes and signed evidence that a
   model change did what it claimed without breaking unrelated behaviour.

HOOD is currently a credible prototype of the first activity and a weak proof of
the second and third. The roadmap is ordered to fix that.

## Ranking rule

Each move is ranked by:

- **Technical proof:** can a skeptical engineer verify the claim without trust?
- **Reviewer clarity:** can a Wellfound reviewer understand the user, the wedge,
  and the evidence quickly?
- **Differentiation:** does it strengthen the weight-space programming bet rather
  than turn HOOD into another model runner?
- **Cost:** effort and risk relative to the proof it unlocks.

The ranking deliberately puts evidence before features. A smaller tool with a
reproducible result is more credible than a broader tool with a compelling demo.

## Ranked next steps

### 1. Publish a reproducible evidence pack

**Why first:** the current claims rest on an internal demo, 45 tests, and
screenshots. There is no public benchmark, no held-out set, and no independent
rerun. Technical reviewers will discount everything else until this exists.

**Deliverable**

- A checked-in benchmark command or script that runs baseline and candidate
  models through a fixed probe suite.
- A held-out probe set that is not used to tune the demo.
- Published results for: target behaviour change, unrelated-behaviour drift,
  rollback exactness, replay determinism, guard false accept/reject counts,
  latency, and memory.
- Raw JSON artifacts plus a readable results page that includes failures.

**Acceptance:** one command on a clean checkout reproduces the published table;
CI runs it; an outside engineer can rerun it without private instructions.

**Effort:** medium. **Main risk:** a benchmark that only proves the synthetic
demo can pass its own probes. The held-out set and failure reporting are the
antidote.

### 2. Add one real-model editing path

**Why second:** the GGUF runner proves HOOD can run a real model, but the editor
still operates on the synthetic `kitchen` graph. That is the ceiling on
technical credibility. “It edits a model” must eventually mean a real model.

**Deliverable**

- One supported small open model, selected by an engineering spike rather than a
  marketing guess.
- A documented tensor-mapping path and a deliberately limited operation set:
  start with slice replacement and scale, then add memory/hook edits only where
  the architecture supports them.
- A public before/after example with the same safety and probe gates.
- An explicit unsupported list: architectures, quantisations, and edits that do
  not apply.

**Acceptance:** a clean checkout performs a reproducible edit on real weights,
rolls it back exactly, and publishes the result. No claim of arbitrary model
support.

**Effort:** large. **Main risk:** graph and tensor mapping is deeper than it looks.
Timebox the spike; if one architecture cannot be supported honestly, narrow the
product before expanding it.

### 3. Make the release real

**Why third:** there is no tag, release, CI, changelog, or downloadable artifact.
A reviewer should not have to build a Rust workspace to evaluate the project.

**Deliverable**

- macOS CI that runs the workspace tests and builds an artifact.
- A tagged `v0.2.0` with release notes, checksums, and an install path.
- A `CHANGELOG.md` and a compatibility matrix.
- A signed/notarized app only if distribution warrants it; source install is an
  acceptable first step if documented well.

**Acceptance:** a fresh Mac can install and run the documented demo in under ten
minutes; CI proves the test state of the tag.

**Effort:** small to medium. **Main risk:** release engineering becomes a
distraction from the evidence pack; keep the first release deliberately plain.

### 4. Run three structured external pilots

**Why fourth:** Wellfound reviewers need evidence that someone other than the
builder cares, and technical reviewers need to see where the workflow breaks.

**Deliverable**

- Three design partners: for example, an interpretability researcher, a
  small-model product team, and a model-safety/QA engineer.
- A fixed task per pilot: make one edit, run the gate, roll back, and explain
  what evidence they trusted.
- A short public case study for each, with permission, including what failed.
- A public issue list derived from the pilots.

**Acceptance:** three external users complete the loop without the builder
driving; at least one says they would repeat the workflow. Do not use logos or
testimonials that cannot be verified.

**Effort:** medium. **Main risk:** friends being polite. Measure task completion
and repeat intent, not compliments.

### 5. Write the technical contract

**Why fifth:** the architecture is interesting, but the semantics are currently
spread across code and a design log. A reviewer needs one place that defines
what a commit means, what the gate actually checks, and where it can fail.

**Deliverable**

- A technical note covering copy-on-write staging, commit/rollback guarantees,
  gate formulas and tolerances, lineage/checkpoints, patch schema, and failure
  modes.
- A threat model for local model/runner downloads and the unauthenticated
  loopback API.
- A “known limits” section that is linked from the README.

**Acceptance:** an engineer who has not read the source can implement a
compatible gate check or replay a patch from the document alone.

**Effort:** medium. **Main risk:** documenting aspirations as behaviour. Every
claim must point to code or a test.

### 6. Define a typed edit protocol and agent API

**Why sixth:** this is the weight-space programming bet. The current UI is a
good human demo, but an AI or external tool needs a stable, reviewable patch
contract. This should follow the evidence and pilot work, not precede it.

**Deliverable**

- A versioned patch schema for tensor, memory, and hook operations.
- `diff`, `apply`, `replay`, and `explain` operations with deterministic output.
- A proposal → gate → human approval → commit flow, with an audit record.
- A loopback API and a small reference client; no cloud requirement.

**Acceptance:** an external script or agent can propose an edit, a human can
review the evidence, and a third party can replay the committed result exactly.

**Effort:** medium to large. **Main risk:** designing a protocol before real
users have exposed the real primitives. Keep the first schema narrow.

### 7. Turn probes into reusable packs and certification

**Why seventh:** this is the most plausible paid surface. Enterprises do not
buy “weight editing”; they buy evidence that a model change is safe, bounded,
and reviewable.

**Deliverable**

- Three probe packs with a clear domain and failure criteria, for example
  factuality/preservation, safety/refusal behaviour, and style/tool behaviour.
- A signed or checksummed result manifest that identifies the model, patch,
  baseline, probe set, and gate result.
- A comparison report across two model versions.

**Acceptance:** a pack can be run by an outside user and produces the same
verdict; the report is understandable without reading the source.

**Effort:** medium. **Main risk:** weak probes create false confidence. Publish
probe limitations and do not call it certification until the methodology is
externally reviewed.

### 8. Harden the supply chain

**Why eighth:** HOOD downloads a runner and models, then invites users to edit
weights. Local-first does not mean trust-free.

**Deliverable**

- SHA-256 manifests for runner and model files, verified on install.
- Signed release artifacts and a documented verification command.
- A threat model covering malicious GGUF files, runner replacement, loopback
  exposure, and patch import.
- A clear no-auth warning and a safe default bind.

**Acceptance:** a tampered artifact fails verification with a useful error; the
docs explain what is and is not trusted.

**Effort:** small to medium. **Main risk:** security theater without a real
threat model; pair it with the technical note.

### 9. Scale and cross-platform support

**Why last:** Linux/Windows and larger models expand the market, but they are
expensive and do not fix the credibility gap. Do them after the evidence and
real-model path exist.

**Deliverable:** a supported platform matrix, a larger-model spike, and measured
performance rather than optimistic claims.

**Acceptance:** a documented support tier, not “works everywhere.”

**Effort:** large. **Main risk:** fragmenting a small team before the core loop
is proven.

## Other bets

These are hypotheses to validate, not commitments. The commercial case is not
“charge for tensor edits”; it is that every repeated model change creates work
for a reviewer, a test, and a record. The bets below monetize that recurrence,
not one-off novelty.

### Bet A — Weight-space programming becomes a layer

**Thesis:** edits should be typed, diffable, replayable artifacts with
provenance, not one-off UI actions. If HOOD owns the semantics of a weight patch,
it can be the runtime and review surface for other tools.

**Why it can be lucrative:** every model change needs a record, a test, and a
way to reproduce it. A shared patch format creates switching costs and an
ecosystem around probes, patches, and review.

**Proof needed:** an external tool imports/exports a patch; two independent
implementations agree on replay.

### Bet B — Human + AI co-editing

**Thesis:** agents can propose many candidate edits cheaply; humans should review
evidence, not hand-edit tensors. HOOD can be the approval and audit layer between
an agent and a model.

**Why it can be lucrative:** agent-generated changes are getting cheaper, but
trustworthy changes are not. The scarce layer is evaluation, provenance, and
approval.

**Proof needed:** one external agent proposes a patch; the gate rejects at least
one unsafe proposal; a human commits the accepted one with a replayable record.

### Bet C — Model QA and change certification

**Thesis:** teams need evidence that a model change preserved required behaviour.
Probe packs, signed manifests, and version comparisons are a product, not a
feature.

**Why it can be lucrative:** model maintenance is recurring, and audits are
expensive. A credible evidence report can be sold to teams that cannot justify a
full retrain.

**Proof needed:** three design partners use a report in a real review; one pays
for a repeat run.

### Bet D — Local, private customization

**Thesis:** regulated, edge, and privacy-sensitive users cannot send weights or
data to a hosted editing service. A local Mac workbench is a wedge; Linux and
Windows follow demand.

**Why it can be lucrative:** local-first is a trust position that hosted
competitors cannot copy without changing their architecture.

**Proof needed:** one privacy-sensitive pilot completes an edit without network
access; the user confirms that locality was the reason they engaged.

### Bet E — Patch registry and model supply chain

**Thesis:** if patches are portable, teams can share, review, and compose them
against known model versions—like a package registry for behaviour changes.

**Why it can be lucrative:** a registry with provenance and test results becomes
more valuable as the number of models and patches grows.

**Proof needed:** ten external patches replay successfully against the declared
model version; at least two are reused by another user.

### Bet F — Research and teaching instrument

**Thesis:** a deterministic, inspectable model is a strong teaching and
reproducibility environment. It can seed adoption before real-model editing is
mature.

**Why it can be lucrative:** it builds a community and a pipeline of technical
users, and it makes the core ideas legible to reviewers.

**Proof needed:** one course/lab or paper uses HOOD and publishes a reproducible
exercise.

## Business-model hypotheses

Keep the local core open source. The credible paid surfaces are the ones that
benefit from trust and repetition:

- Team review, audit history, and approval workflows.
- Probe packs and signed change reports.
- Enterprise integrations and supported model adapters.
- Design-partner services while the protocol is being validated.

Avoid hosted weight storage in the first phase: it adds cost, security burden,
and a trust problem that undercuts the local-first position.

## Sequence and gates

### Gate A — before collaboration or paid features

- Evidence pack is reproducible by an outsider.
- One real-model edit works and rolls back.
- Three external pilots have been run.

If this gate fails, do not build team features. Narrow the product or the model
scope first.

### Gate B — before a 1.0 SDK

- An external implementer has built against the patch schema.
- The schema has survived at least one breaking revision with a migration.
- The benchmark covers the supported model families.

### Gate C — before selling certification

- Probe methodology has been reviewed by someone outside the project.
- Results are reproducible across machines.
- The report states its own limits and false-confidence risks.

## Scoreboard

Track proof, not vanity:

**Technical**

- Three independent benchmark reruns.
- At least two real model families supported, or one family with a very clear
  scope.
- Exact rollback on every supported operation.
- Install-to-first-edit under ten minutes.
- Zero unverifiable claims in the README.

**Wellfound / market**

- Three completed design-partner pilots.
- Ten qualified conversations with the named ICP.
- One public case study with a real task and a real failure.
- A clear answer to “who uses this weekly and why.”

## Risks and stop rules

| Risk | Mitigation |
| --- | --- |
| Real-model support is much harder than the demo | Timebox a one-architecture spike; publish the supported subset, not a promise. |
| Benchmarks overfit the demo | Held-out probes, raw artifacts, failure reporting, external reruns. |
| The category is too niche | Test three ICPs before expanding; keep the research/teaching wedge as a fallback. |
| Agent integration is premature | Validate human workflows and patch schema first. |
| Single maintainer / bus factor | Document architecture, keep tests honest, recruit one external contributor before 1.0. |
| Local-first security is taken for granted | Publish the threat model and verify downloads. |
| A closer tool (for example NeuronDump) expands into the same loop | Compete on evidence, audit, and protocol, not on graph visuals or model count. |

**Stop rules**

- If no outsider can reproduce the benchmark, fix the instructions and harness
  before adding features.
- If pilots do not repeat the workflow, do not build collaboration software.
- If the real-model path cannot be made honest within the timebox, position HOOD
  as a research/teaching instrument and say so.
