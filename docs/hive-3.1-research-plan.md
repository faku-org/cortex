# Hive 3.1 research plan

Date: 2026-12-31
Status: draft
Hardware target: local NVIDIA RTX 5070 (12 GB). No training, GPU runs, or paid services are part of this document.

This plan records the Hive 3.1 specification, the hypotheses from Faku's discussion with his AI/ML assistant on 2026-12-30/31, and the experiment phases that follow. Numbers are copied from repository docs, pull requests, and issues. Each number is marked **measured** or **estimated**. P0 close-out numbers come from draft PR [#73](https://github.com/faku-org/cortex/pull/73) (`docs/results-2026-12-30-hive-v3-generalize.md`) and draft PR [#74](https://github.com/faku-org/cortex/pull/74) (`docs/results-2026-12-30-hive-compose.md`). Those PRs are open and not merged; issue #67 stays In Progress until Faku merges them.

## 1. Framing

Cortex is a proof of concept of the Hive architecture:

- a shared **own** base model (124M parameters, 12 layers, 768 dim, tied embeddings, vocab 50304)
- cheap domain adapters (LoRA plus selective tied embedding rows)
- a router
- verifiers

Goal: a useful small LLM whose routing and self-testing reduce hallucination.

**Non-negotiable.** The base and the architecture stay our own. An external pretrained base is never adopted to save compute. External models may act only as teachers for distilled data, or as eval judges.

Hive 3.1 extends the v3 design in [`docs/hive-v3.md`](hive-v3.md) and the execution plan in [`docs/hive-v3-plan.md`](hive-v3-plan.md). It keeps the V3.1 roadmap already written there: hybrid multi-tenant memory, personality, nodes with blackboard and budget, and external modules with signed manifests. Those items are not dropped. Current router actions in code (`train/actions.py`, `train/sft_format.py`) are `answer`, `search`, `execute` (JavaScript in a sandbox), `abstain`, plus `search` then `execute` chains.

## 2. Method

Every phase uses the scientific method for fast iteration:

1. State a falsifiable hypothesis.
2. Pre-register a numeric success criterion.
3. Freeze tests and record sha256 hashes before training.
4. Run leakage checks between train, val, and test.
5. Use 3 seeds.
6. Report paired 95% confidence intervals where two arms share items.
7. Write an honest verdict, including on failure.
8. Put results in `docs/results-*.md` and open a draft PR.

A phase that misses its criterion is a result, not a reason to move the goalposts.

## 3. Progress so far

Faku merged PRs #53, #54, #62, #63 and #64 into `dev`. Dev head is `0de9a6b` (`Merge pull request #64`). Those five PRs are Done. Issue #56 is closed.

P0 experiments are finished on draft PRs. [#73](https://github.com/faku-org/cortex/pull/73) reports the paraphrase-generalization run and fails the unseen-phrasing goal. [#74](https://github.com/faku-org/cortex/pull/74) reports the oracle-plan composition probe. Both draft PRs are CI green. Issue [#67](https://github.com/faku-org/cortex/issues/67) stays In Progress until Faku merges those PRs.

The merged docs on `dev` were re-read after `git fetch origin` and `git merge --no-ff origin/dev` (already up to date at `0de9a6b`): [`docs/results-2026-12-30-hive-h1.md`](results-2026-12-30-hive-h1.md), [`docs/results-2026-12-30-hive-rows.md`](results-2026-12-30-hive-rows.md), [`docs/results-2026-12-30-hive-bio-rows.md`](results-2026-12-30-hive-bio-rows.md), [`docs/results-2026-12-30-hive-v3-expand.md`](results-2026-12-30-hive-v3-expand.md), [`docs/results-2026-12-30-hive-trainer-speed.md`](results-2026-12-30-hive-trainer-speed.md), [`docs/hive-v3.md`](hive-v3.md). Baseline numbers in section 3.2 match those files.

### 3.1 Merged pull requests

| PR                                                | What landed                                                         | Status                                       |
| ------------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------- |
| [#52](https://github.com/faku-org/cortex/pull/52) | H1 modular adapters vs monolithic fine-tune, expanded follow-up     | Done (measured; later superseded, see 3.1.1) |
| [#53](https://github.com/faku-org/cortex/pull/53) | Guard reporting split from the learned gate; theory diagnosis D1-D4 | Done                                         |
| [#54](https://github.com/faku-org/cortex/pull/54) | Selective tied embedding rows for math and biology                  | Done                                         |
| [#62](https://github.com/faku-org/cortex/pull/62) | 105 math + 253 biology concepts, frozen paraphrase test             | Done                                         |
| [#63](https://github.com/faku-org/cortex/pull/63) | Faster Hive trainer, same loss                                      | Done                                         |
| [#64](https://github.com/faku-org/cortex/pull/64) | Apache-2.0 coverage for the published weights                       | Done                                         |

### 3.1.1 PR #52 numbers that are superseded

These H1 figures were measured and remain in [`docs/results-2026-12-30-hive-h1.md`](results-2026-12-30-hive-h1.md). They are not the Hive 3.1 baseline.

| PR #52 figure                                   | Value                 | Kind                                          |
| ----------------------------------------------- | --------------------- | --------------------------------------------- |
| Expanded guarded modular vs monolithic, math    | 44.83% vs 49.04%      | measured, later superseded                    |
| Expanded guarded modular vs monolithic, biology | 34.11% vs 44.57%      | measured, later superseded                    |
| Original 2-class domain router accuracy         | 99.87%                | measured, later superseded as a routing claim |
| Zero forgetting on the guarded modular arm      | replay deltas 0.00 pt | measured, later superseded                    |

Why they are superseded:

- PR #53 showed that zero forgetting was by construction. The contract guard matched only two biology suffixes, `Respondé solo con el número.` and `Respondé con una sola palabra.`, and forced the frozen base on every other prompt, including math. Guarded math 44.83% was base-model behavior. The learned gate alone still misrouted 64.5% of external prompts.
- PR #54 replaced the LoRA-only adapter results with selective embedding rows.
- PR #62 replaced the old H1 tests with the frozen 105 math / 253 biology paraphrase tests.

The 99.87% router number was in-domain 2-class accuracy on math vs biology. It is not evidence of OOD routing.

### 3.2 Measured results used as the Hive 3.1 baseline

Sources: [`docs/results-2026-12-30-hive-h1.md`](results-2026-12-30-hive-h1.md), [`docs/results-2026-12-30-hive-rows.md`](results-2026-12-30-hive-rows.md), [`docs/results-2026-12-30-hive-bio-rows.md`](results-2026-12-30-hive-bio-rows.md), [`docs/results-2026-12-30-hive-v3-expand.md`](results-2026-12-30-hive-v3-expand.md), [`docs/results-2026-12-30-hive-trainer-speed.md`](results-2026-12-30-hive-trainer-speed.md), [`docs/results-2026-12-27.md`](results-2026-12-27.md).

| Finding                                             | Value                                                                                                            | Source             | Kind     |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------ | -------- |
| LoRA-only math theory after H1 expansion            | 0/96 train exact, all 3 seeds                                                                                    | H1 results         | measured |
| Selective math rows                                 | 211 rows, 3.936% of 124M trainable                                                                               | rows results       | measured |
| Selective math theory test                          | mean 48.61% (11/24, 11/24, 13/24)                                                                                | rows results       | measured |
| Monolithic math theory test on the same 24-item set | mean 36.11% (8/24, 9/24, 9/24)                                                                                   | rows results       | measured |
| Selective biology test, adapter forced              | mean 48.45% vs monolithic 44.57%                                                                                 | bio-rows results   | measured |
| Combined selective adapters, H1 expanded set        | 9,719,808 params, 7.839% of 123,999,744                                                                          | bio-rows results   | measured |
| Expanded frozen set                                 | 105 math concepts, 253 biology facts                                                                             | v3-expand          | measured |
| Expanded math test, adapter forced                  | selective 15.40% vs monolithic 11.75%                                                                            | v3-expand          | measured |
| Expanded biology test, adapter forced               | selective 13.57% vs monolithic 5.86%                                                                             | v3-expand          | measured |
| Combined selective params on expanded set           | 9,826,560, 7.925% of 123,999,744                                                                                 | v3-expand          | measured |
| Train exact on expanded set                         | math selective 720/735, 674/735, 714/735; biology 1753/1771, 1695/1771, 1744/1771                                | v3-expand          | measured |
| Word-answer test exact, seed 0                      | math selective 4/124; biology selective 33/420                                                                   | v3-expand          | measured |
| Math action errors on expanded selective test       | 2, 1, 1 of 210                                                                                                   | v3-expand          | measured |
| Learned 3-class gate, external misroute             | 64.5% of external prompts sent to a domain adapter                                                               | H1 results         | measured |
| Arithmetic family, router v2                        | 50.7% base decode to 84.0% with copy-constraint                                                                  | results 2026-12-27 | measured |
| Trainer speed, real tokens/s                        | math 1.66x, biology 1.94x, monolithic 1.53x                                                                      | trainer-speed      | measured |
| Peak VRAM, fast vs legacy bench                     | math 2.16 to 1.77 GB (18.1% less); biology 2.17 to 1.63 GB (24.9% less); monolithic 3.56 to 2.60 GB (27.0% less) | trainer-speed      | measured |
| Full biology selective seed 0 wall time             | 130.4 s to 51.5 s, same low val range                                                                            | trainer-speed      | measured |

The 92-99% train exact range on the expanded set is memorization: held-out wording stays low for every arm.

### 3.3 Composition probe (draft PR #74)

Source: [`docs/results-2026-12-30-hive-compose.md`](https://github.com/faku-org/cortex/blob/exp/hive-compose-oracle-plan-pr/docs/results-2026-12-30-hive-compose.md) on draft PR [#74](https://github.com/faku-org/cortex/pull/74). Inference only, local RTX 5070, gold plan given. No planner was trained. The PR is not merged.

| Finding                                             | Value                                                       | Kind             |
| --------------------------------------------------- | ----------------------------------------------------------- | ---------------- |
| Two-part questions                                  | 100 items (50 independent, 50 dependent), gold plan given   | measured, PR #74 |
| Median time to first released answer, all questions | 438.352 ms hold_all to 81.582 ms incremental_sequential     | measured, PR #74 |
| Dependent part 2 after a wrong first number         | 0/12 seed 0, 0/8 seed 1, 0/6 seed 2; total 0/26; no abstain | measured, PR #74 |
| Independent both-parts exact, seed 0                | 6.0%                                                        | measured, PR #74 |
| Independent biology word-answer part 1, seeds 0-2   | 10-16%                                                      | measured, PR #74 |
| Independent arithmetic execute part 2               | about 46%                                                   | measured, PR #74 |

Incremental sequential release is the scheduling gain. Interleaved concurrent did not beat it on first release (98.149 ms vs 81.582 ms p50 across all questions). Low accuracy is module-bound: after a wrong numeric part 1 the model passed the number through and never abstained.

### 3.4 Paraphrase generalization (draft PR #73)

Source: [`docs/results-2026-12-30-hive-v3-generalize.md`](https://github.com/faku-org/cortex/blob/exp/hive-v3-generalize/docs/results-2026-12-30-hive-v3-generalize.md) on draft PR [#73](https://github.com/faku-org/cortex/pull/73). 18/18 trainings and the remaining 19 evals completed. Frozen `data-gen/hive-v3/` hashes unchanged. Adapters forced on; routing was not measured. The PR is not merged.

The run failed the unseen-phrasing goal.

| Finding                                            | Value                                            | Kind             |
| -------------------------------------------------- | ------------------------------------------------ | ---------------- |
| Math test mean, orig selective vs aug selective    | 15.87% vs 22.70%                                 | measured, PR #73 |
| Biology test mean, orig selective vs aug selective | 16.40% vs 16.60%                                 | measured, PR #73 |
| Math test mean, aug selective vs aug mono          | 22.70% vs 12.38%; selective beat mono every seed | measured, PR #73 |
| Biology test mean, aug selective vs aug mono       | 16.60% vs 8.76%; selective beat mono every seed  | measured, PR #73 |
| Math word exact, aug selective                     | 6/124, 5/124, 10/124                             | measured, PR #73 |
| Combined adapters                                  | 8.73% of 123,999,744                             | measured, PR #73 |
| Math seed 1, aug minus orig selective              | -0.95 pt, CI [-7.14, +4.76]                      | measured, PR #73 |
| Biology seed 1, aug minus orig selective           | -4.55 pt, CI [-7.91, -1.38]                      | measured, PR #73 |

Augmented math rose on the mean, but the gain is almost entirely numeric. Math word exact stayed near 4-8%. Biology selective stayed near 16.5% on the mean, with seed 1 worse than the original recipe. Extra train styles still wrap the same definition. The main remaining failure is math word questions on unseen wording: the adapter still emits a number.

## 4. Diagnosed failure modes

| Mode                               | Evidence                                                                                                     | Kind                |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------- |
| Answer-type confusion              | Math word questions answered with a frequent training number such as `100` or `2`                            | measured, v3-expand |
| Another memorized concept's answer | Biology misses such as `timina` to `uracilo`, `lisosoma` to `membrana`                                       | measured, bio-rows  |
| Wrong action routing               | Theory prompts sent to `execute`: 11/24 test on H1 expanded adapters; expanded v3 math action errors 2, 1, 1 | measured            |
| Arithmetic copy errors             | Router v2 arithmetic 50.7% without copy-constraint; Hive math execute still near 50% on the H1 replay set    | measured            |
| Error cascades                     | Dependent composition: 0/26 after a wrong first number                                                       | measured, PR #74    |
| Small-model overconfidence         | Outcome ECE 0.475 on router v1; Hive theory diagnosis showed high confidence on wrong or garbled answers     | measured            |

## 5. Hypotheses attributed to Faku

These are research hypotheses, not measured results.

### H-F1. Overconfidence from narrow knowledge

A small model assigns one meaning per word or concept. Broader knowledge creates useful doubt (cell: animal, plant, new type). Doubt is where errors are caught.

Experiment: sense enumeration and ambiguity detection as a contract. Measure ECE and whether ambiguity flags predict errors.

### H-F2. Continuous recursive self-improvement

Models do not learn after training. Learning means grow, meet examples, integrate. Scaling tokens has a ceiling when data runs out. Continuous recursive self-improvement (RSI) is the long-term north star.

Hive fit: traces expose failures; a teacher or verifier generates data; a new adapter or selected rows are trained; frozen tests decide keep or discard; other modules stay untouched (no forgetting).

First step: one minimal closed-loop experiment in P7.

### H-F3. Auditability is a critical priority

Know what the model reasons, which decisions it takes, and why. Auditability enables optimization and error detection. The model must always show its reasoning.

### H-F4. Human-readable, efficient thinking

Thinking aloud should be human-readable but efficient. Faku's idea: translate vectors to concepts; concept associations form a statement, keeping vector efficiency with auditability.

Related work:

- Logit lens: intermediate residual streams decoded through the unembedding.
- Anthropic Jacobian lens / J-space, published 2026-07-06: [A global workspace in language models](https://www.anthropic.com/research/global-workspace).
- Sparse autoencoders.
- Concept bottleneck models.

Faithfulness test: corrupt the trace and check that the answer changes. A trace that can be rewritten without changing the answer is not the computation.

### H-F5. Typed immutable items, like a programming language

The model should think in typed immutable items with tags, like HTML, for example `<int>` and `<string>`, carrying metadata (character count, final value, arithmetic, type). The router only detects what it needs. Runtime validation becomes fast.

Design a compact typed tag IR. Token cost is a real tradeoff. `execute` already emits JavaScript, so the IR must not duplicate the sandbox script.

### H-F6. Contracts validate content, not rigid answer types

Answers are mixed: list plus text, numbers plus text. Detect segments, recompute every arithmetic expression exactly, check facts against knowledge cards, and for text check coherence, bias, user norms, and language. Coherence at 124M needs an external local judge model.

### H-F7. Uncertainty-gated revalidation

Full understanding passes. Lower confidence triggers reformulation and revalidation. Example: valid `Que dia es hoy?` versus doubtful `Dia hoy`, which should be mapped to a canonical question by concept association (`dia`: moment in time, `hoy`: present). Dependent sub-questions proceed only if upstream confidence passes a threshold.

### H-F8. Hybrid router

Score prompts by syntax and dependency. Hybrid router = deterministic syntax rules + learned score on base representations + dependency detection. Disagreement is an uncertainty signal. Include a no-adapter option.

### H-F9. Consult action

Modules must be able to ask other modules for help on multi-topic queries. Add a `consult` action. In Hive v3, modules do not call each other directly; `consult` is a request to the router.

### H-F10. Autonomous router is the scalability test

If the autonomous router works, modules can be distilled from existing models and improve.

### H-F11. Text diffusion as a later track

DiffusionGemma is open, Apache 2.0, 26B MoE with 3.8B active parameters, generates 256-token blocks in parallel with bidirectional attention and iterative self-correction, and has lower quality than Gemma 4 (Google, 2026-06-10). Later research track: a small diffusion head or decoder on our own base for revisable reasoning. This track does not replace the own base.

## 6. Hive 3.1 specification

Hive 3.1 keeps every V3.1 item already defined in [`docs/hive-v3.md`](hive-v3.md) and adds the items from the 2026-12-30/31 brief. Nothing in the V3.1 list is dropped.

### 6.0 Spec items by source

| Item                                                                                                                                                 | Source                                    |
| ---------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| Own base, LoRA adapters, typed module contracts, policy gateway router, deny with structured reason                                                  | `docs/hive-v3.md`                         |
| Hybrid multi-tenant memory: BM25 plus dense, per-tenant collections, `propose_update` / `confirm_update`, verifiable delete                          | `docs/hive-v3.md` V3.1                    |
| Personality: style layer from user memory preferences; not a source of truth                                                                         | `docs/hive-v3.md` V3.1                    |
| Nodes: typed contract, blackboard, token/time/round budget, elevated permissions logged, modules may read each other only inside the node            | `docs/hive-v3.md` V3.1                    |
| External modules with signed manifests: adapter format, domain, data license/provenance, capabilities, evals, hash; sandbox acceptance before enable | `docs/hive-v3.md` V3.1                    |
| Node memory writes: node only proposes; Memory confirms                                                                                              | `docs/hive-v3.md` open decision, proposed |
| Guardrails: deterministic allow/deny with auditable code and reason                                                                                  | `docs/hive-v3.md`                         |
| Selective embedding rows                                                                                                                             | measured Hive work after H1, kept in 3.1  |
| Hybrid router with confidence and no-adapter option                                                                                                  | 2026-12-30/31 brief, extends #58          |
| Interpretation step, typed tag IR trace, content contracts, `consult`, JSONL audit, logit lens / J-lens                                              | 2026-12-30/31 brief                       |

V3.0 in `docs/hive-v3.md` allowed at most one router pass plus one module, with no nodes and no dense memory. Hive 3.1 keeps that hop budget for the first served path. V3.1 items stay in the spec and in later phases. Dense retrieval is added only if it improves measured recall, as `docs/hive-v3.md` already requires.

### 6.0.1 Combined Hive 3.1 list

- own base
- adapters: LoRA + selective embedding rows
- hybrid router with confidence
- interpretation step
- typed reasoning trace (concept bottleneck in tag IR), always visible
- content contracts
- `consult` action (router-mediated; same isolation rule as `request(module, args, reason, budget)` in `docs/hive-v3.md`)
- per-query JSONL audit trace
- logit lens / J-lens-style passive audit
- hybrid multi-tenant memory (`docs/hive-v3.md` V3.1)
- personality (`docs/hive-v3.md` V3.1)
- nodes with blackboard and budget (`docs/hive-v3.md` V3.1)
- external modules with signed manifests (`docs/hive-v3.md` V3.1)

### 6.1 Per-query JSONL audit schema

One JSON object per query, one object per line:

| Field            | Content                                                                       |
| ---------------- | ----------------------------------------------------------------------------- |
| `query_id`       | Stable id                                                                     |
| `prompt`         | Raw user text                                                                 |
| `interpretation` | Canonical question, senses, ambiguity flags                                   |
| `concepts`       | Concept bottleneck list                                                       |
| `router`         | Action, module or none, probabilities, reason, syntax vs learned disagreement |
| `modules_called` | Ordered list, including `consult` hops and node id if a node was opened       |
| `trace`          | Typed tag IR                                                                  |
| `contracts`      | Each check and pass/fail                                                      |
| `memory`         | Tenant, collections read, cards, propose/confirm ids                          |
| `personality`    | Style layer applied; must not change facts                                    |
| `manifest`       | External module hash if a signed plugin ran                                   |
| `confidence`     | Calibrated scores                                                             |
| `answer`         | Final mixed answer or abstention                                              |
| `lens`           | Optional logit-lens / J-lens top tokens per layer                             |

### 6.2 Compact typed tag IR (draft)

```text
<q type="fact" lang="es">Que dia es hoy?</q>
<sense concept="dia">moment in time</sense>
<sense concept="hoy">present</sense>
<int name="n_chromosomes" value="46" chars="2"/>
<arith expr="12*8" value="96"/>
<consult module="biology" reason="needs organelle fact"/>
```

Keep tags short. Measure extra tokens and latency against a no-trace arm in P4.

### 6.3 Pipeline

```mermaid
flowchart TD
  Q[User query] --> I[Interpretation and ambiguity flags]
  I --> R[Hybrid router with confidence]
  R -->|no adapter| B[Frozen own base]
  R -->|domain| A[LoRA plus selective rows]
  R -->|search| S[Hybrid multi-tenant memory]
  R -->|execute| E[JS sandbox]
  R -->|consult| C[Router-mediated module help]
  R -->|open node| N[Node blackboard and budget]
  R -->|deny or abstain| X[Deny or abstain]
  B --> T[Typed tag IR trace]
  A --> T
  S --> T
  E --> T
  C --> T
  N --> T
  T --> K[Content contracts and guardrails]
  K --> P[Personality style layer]
  P --> G{Confidence gate}
  G -->|pass| O[Answer plus JSONL audit]
  G -->|fail| I
  L[Logit lens or J-lens passive audit] -.-> T
  M[Signed external module manifest] -.-> A
```

## 7. Phases

Expected improvements below are **expected**, not measured. GPU budgets are **estimated** local RTX 5070 hours unless a cited wall time is marked measured.

### P0. Close current work

**Done for experiments; draft PRs still open.** PRs #53, #54, #62, #63 and #64 are merged into `dev` at `0de9a6b`. Issue #56 (dataset expansion) is closed. Project status for those items is Done.

**Hypothesis.** The paused paraphrase-augmentation run can be finished and reported without changing the frozen #62 test, and the remaining evals will confirm or falsify the partial math gain.

**Success criterion.** 19 remaining evals complete; results doc with 3-seed numbers where available; draft PR from `exp/hive-v3-generalize`; frozen test hashes unchanged. Met by draft PRs [#73](https://github.com/faku-org/cortex/pull/73) and [#74](https://github.com/faku-org/cortex/pull/74).

**Verdict.** Failed the unseen-phrasing goal. Aug selective mean test exact is 22.70% math and 16.60% biology, versus orig selective 15.87% math and 16.40% biology. Aug selective beat aug mono every seed. Math word answers stayed 6-10/124. Composition (PR #74): incremental sequential cut median time to first answer from 438.352 ms to 81.582 ms; dependent part 2 after a wrong first number stayed 0/26 with no abstain.

**Depends on.** Local checkpoints from the generalization run. The merge close-out of #53 #54 #62 #63 #64 is Done.

**GPU budget.** Eval only. Issue [#67](https://github.com/faku-org/cortex/issues/67) stays In Progress until Faku merges PRs #73 and #74.

### P1. Audit trace and logit lens

**Hypothesis.** A per-query JSONL trace plus passive logit-lens dumps can be added with no training, and a later viewer can read the schema without changing model outputs.

**Success criterion.** 100% of eval queries emit schema-valid JSONL; greedy answers match the current eval pipeline on a frozen 50-item smoke set; lens dumps include every layer.

**Expected improvement.** Zero accuracy change (audit only). Latency overhead estimated under 20% on the smoke set.

**Depends on.** P0 report, so the eval entry points are stable.

**GPU budget.** Inference only, estimated 1-2 h. No training.

### P2. Hybrid router with confidence and no-adapter option

Reuses [#58](https://github.com/faku-org/cortex/issues/58).

**Hypothesis.** Deterministic syntax rules plus a learned score on base representations plus a no-adapter class will cut OOD adapter misroutes well below the measured 64.5% learned-gate rate, without the handwritten template guard.

**Success criterion.** On a new frozen OOD set, disjoint from train and from the old external n=386 set: adapter false-activation rate <= 10%; in-domain routing accuracy >= 90%; ECE <= 0.10 after calibration; disagreement between syntax and learned scores predicts misroutes with AUROC >= 0.70.

**Expected improvement.** External-style hallucination falls because adapters stay off for OOD prompts. Expected, not measured.

**Depends on.** P0. Fresh OOD set frozen before training.

**GPU budget.** Head training is cheap; estimated 1-3 h including eval.

**Outcome (2026-12-31).** Three iterations on the same five pre-registered gates, all FAIL (PRs #76, #77, and the P2c branch). Best in-domain routing reached 82.35% (rule-wins policy) but adapter false activation stayed near 32% because no-rule OOD items fall through to the learned head with high confidence; a val-fit OOD guard did not transfer. Routing ECE never went below 0.16. Two defects were found and fixed along the way: an eval worktree without `node_modules` silently killed every sandbox execute call, and tokenless abstain items scored confidence 0 and inverted calibration AUROC. Arithmetic operand generation on new phrasings remains at 0% on the model path; a labeled deterministic parser baseline scores 100% on the same items. Details: `docs/results-2026-12-31-hive-hybrid-router.md`, `docs/results-2026-12-31-hive-hybrid-router-b.md`, `docs/results-2026-12-31-hive-hybrid-router-c.md`. P2 stays open: the guard needs deployment-like OOD training data, and rule confidence needs calibration from val rule precision.

### P3. Content contracts, consult, dependency gating

Reuses [#57](https://github.com/faku-org/cortex/issues/57) and [#59](https://github.com/faku-org/cortex/issues/59).

**Hypothesis.** Content contracts that recompute arithmetic and check knowledge cards, plus a confidence gate on dependent sub-questions, will stop the 0/26 cascade and cut math action errors without template guards.

**Success criterion.** Dependent-part exact match after a wrong upstream answer: 0 propagated errors on the remasured composition set, or abstention on those items; coverage reported. Math theory `execute` misroutes on the current frozen theory test fall by at least 50% relative to the P0 baseline, with arithmetic exact not worse by more than 1 pt. Arithmetic expressions in answers recomputed exactly with 0 silent mismatches on a frozen contract set.

**Expected improvement.** Composition joint accuracy rises because wrong first answers no longer feed the second part. Expected, not measured.

**Depends on.** P2 for routing. #59 remasure on a free GPU.

**GPU budget.** Mostly runtime and eval, estimated 2-4 h. Adapter retraining for #57 if needed, estimated 1-2 h.

### P4. Typed tag IR reasoning

**Hypothesis.** A compact typed tag IR as a concept bottleneck will make reasoning auditable, and corrupting the trace will change the answer if the trace is faithful.

**Success criterion.** Faithfulness: corrupting a content tag changes the final answer on >= 80% of a frozen 50-item set. Accuracy drop vs no-trace arm <= 2 pt on the frozen Hive tests. Median latency increase <= 30%. Extra tokens reported. Always-visible traces on 100% of answered queries.

**Expected improvement.** Better error localization; accuracy may stay flat. Expected, not measured.

**Depends on.** P1 schema. P3 contracts, so IR fields can be checked.

**GPU budget.** SFT of the trace format, estimated 2-4 h for 3 seeds if adapters are reused; full retrain estimated under 6 h.

### P5. Teacher distillation and tokenizer audit

Reuses [#37](https://github.com/faku-org/cortex/issues/37). External models are teachers only.

**Hypothesis.** Paraphrase and data distillation from a larger **local** teacher, plus a tokenizer/embedding audit, will raise held-out word-answer exact without touching the frozen test.

**Success criterion.** Frozen math and biology test hashes unchanged. Word-answer exact on the frozen tests rises by >= 5 pt mean over 3 seeds vs the P0 selective baseline, paired CI excluding 0 on at least one domain. Tokenizer decision recorded: keep GPT-2 unless a candidate reduces Spanish/code/science sequences by >= 10% on a reserved set (threshold from `docs/hive-v3-plan.md`). Embedding audit reports untrained-row count, frequency, and cosine collisions.

**Expected improvement.** Word answers move off the measured 4/124 and 33/420 seed-0 floor. Expected, not measured.

**Depends on.** P0 frozen hashes. Local teacher only; no paid API.

**GPU budget.** Teacher generation estimated 4-8 h if the teacher fits in 12 GB quantized; student adapter retrain estimated 1-2 h for 3 seeds. Tokenizer audit is CPU.

### P6. End-to-end eval, then real benchmarks

Reuses [#38](https://github.com/faku-org/cortex/issues/38).

**Hypothesis.** With the hybrid router and selective adapters, Hive matches or beats a monolithic fine-tune trained with replay, on domain accuracy, with replay drop <= 1 pt.

**Success criterion.** Hive within 1 pt of monolithic, or better, on math and biology frozen tests, 3 seeds, paired 95% CI. Replay drop <= 1 pt on arithmetic, Code Mode, router actions, and a fresh OOD set. Then run `lm-evaluation-harness` plus Spanish sets Belebele, XNLI, PAWS-X, Global-MMLU es. SmolLM2-135M is a comparison point only, never a base.

**Expected improvement.** First honest end-to-end Hive vs monolithic number with routing on. Expected, not measured.

**Depends on.** P2, P3. P4 if the trace is part of the served path.

**GPU budget.** Eval-heavy, estimated 4-8 h. Monolithic replay control retrain estimated 1-2 h.

P6 is the V3.0-style two-module eval from `docs/hive-v3.md`: shared base, adapters, contracts, latency budget. Nodes and dense hybrid memory stay out of the P6 hop budget.

### P7. Scale, RSI loop, diffusion track, third domain, planner, and retained V3.1 items

Reuses [#40](https://github.com/faku-org/cortex/issues/40), [#41](https://github.com/faku-org/cortex/issues/41), [#39](https://github.com/faku-org/cortex/issues/39), [#61](https://github.com/faku-org/cortex/issues/61), [#60](https://github.com/faku-org/cortex/issues/60).

**Hypothesis.** A 350M own base, more pretraining tokens, and a closed RSI loop will raise narrow-domain routing and tool use more than adding Hive modules on 124M alone.

**Success criterion.**

- 350M: pretrain from scratch on our tokenizer decision; Hive recipe repeated; frozen tests beat the 124M Hive end-to-end score by >= 5 pt mean, or the run is reported as a failed scale step.
- Local 350M time, **estimated, unmeasured**, assuming ~50 effective TFLOPS and 6ND: 7B tokens about 3-5 days; 20B tokens about 10-14 days on the RTX 5070. MI300X path stays behind #41 and needs a cost estimate and confirmation before any paid run.
- DDP (#39) required before 1B.
- RSI minimal loop: one failure-driven adapter or row update is kept only if frozen tests improve by >= 1 pt and other modules drop by <= 1 pt.
- Third domain (#61): add a module without retraining existing adapters; routing and forgetting reported for 1, 2, and 3 modules.
- Planner (#60): beat a no-plan baseline on split and dependency F1; compare with the gold plan from #59.
- Diffusion track: design note only in this phase unless a later plan authorizes a small own-base diffusion head.

Retained V3.1 items from `docs/hive-v3.md` (not new inventions of this brief). Each extra hop must pay measured p50/p95 latency, RAM, and VRAM, as that doc already requires.

- Hybrid multi-tenant memory: keep BM25/graph first; add dense retrieval only if recall rises on a frozen set. Tenant collections, read/write permissions, `propose_update` / `confirm_update`, verifiable delete. Success: dense recall beats BM25 by a pre-registered margin, or dense stays off. Cross-tenant read rate = 0.
- Personality: style adapter or composed policy from user preferences. Success: style metrics change; fact exact match and deny behavior do not change by more than 1 pt.
- Nodes with blackboard and budget: router opens a node only for multi-module tasks. Node may propose memory writes; Memory confirms. Success: two-module node tasks beat isolated single-module answers on a frozen set; budget overruns deny with a structured reason; every elevated permission is in the JSONL trace.
- External modules with signed manifests: plugin fields from `docs/hive-v3.md` (adapter format, domain, license/provenance, capabilities, evals, hash). Success: unsigned or hash-mismatched plugins never enable; accepted plugins pass a frozen sandbox eval; no access to another tenant's weights or memory.

**Expected improvement.** See section 8. Judgment, not measured. V3.1 hops are expected to add latency; that cost is measured, not assumed away.

**Depends on.** P5 tokenizer decision, P6 124M end-to-end baseline. V3.1 memory, personality, nodes, and signed manifests depend on P6 and on the router deny path.

**GPU budget.** 124M Hive repeats estimated 1-2 days. 350M local pretrain estimated 3-14 days as above. V3.1 memory and node evals estimated 4-8 h after P6. No paid compute in this documentation task.

## 8. Expected scaling (judgment, not measured)

| Own base     | Judgment                                                                                                 |
| ------------ | -------------------------------------------------------------------------------------------------------- |
| 124M (today) | Hive PoC. Adapters can beat monolithic on narrow frozen tests. Held-out wording and routing remain weak. |
| 350M         | Router, classifier, and tool use in narrow domains become usable.                                        |
| 1B           | Useful Spanish assistant for narrow tool tasks where modularity pays.                                    |
| 4B           | Acceptable general assistant.                                                                            |

The biggest lever is pretraining tokens of our own base. Hive modules do not replace that lever.

## 9. Out of scope for this document

- Training, eval runs, or GPU jobs
- Merging PRs
- Paid APIs or MI300X jobs
- Adopting an external pretrained base
- Dropping V3.1 items already defined in `docs/hive-v3.md`
- The abandoned branch `docs/hive-3.1-research-plan`

## 10. Issue map

| Phase | Issues                                                                                                                                                                  |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0    | #67 close-out still In Progress until Faku merges; #56 closed and Done; PRs #53 #54 #62 #63 #64 Done; draft PRs #73 #74 open                                            |
| P1    | #66 audit traces                                                                                                                                                        |
| P2    | #58 hybrid router                                                                                                                                                       |
| P3    | #57, #59, #65 content contracts and consult                                                                                                                             |
| P4    | #68 typed tag IR                                                                                                                                                        |
| P5    | #37 tokenizer audit, #69 teacher distillation                                                                                                                           |
| P6    | #38 end-to-end eval                                                                                                                                                     |
| P7    | #39, #40, #41, #60, #61, #70 RSI loop, #71 diffusion track; V3.1 memory, personality, nodes, signed manifests from `docs/hive-v3.md` stay in P7 until separately issued |
