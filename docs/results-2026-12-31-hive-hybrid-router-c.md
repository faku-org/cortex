# Hive hybrid router iteration P2c: arithmetic root cause, OOD guard, confidence fix

Date: 2026-12-31
Hardware: local NVIDIA RTX 5070. No paid compute. Final evals ran with trace and logit lens on. Wall time 9.1 min, peak VRAM 1776 MiB, under the 45 min budget.
Issue: [#58](https://github.com/faku-org/cortex/issues/58) (arithmetic detail in #57).
Pre-registration: P2c comment on #58, posted before this evaluation. Same five gates as P2 and P2b.
Stack: `exp/hive-hybrid-router-c`. The P2 and P2b branches were merged into `dev` on 2026-12-31 (PRs #75, #76, #77), so this branch merges `origin/dev` and the draft PR targets `dev`.

## Arithmetic root cause (reproduced on 10 items before fixing)

Two stacked defects, both reproduced with the model path on route-b arithmetic prompts (`Calcula A mas B y devolve el total.`):

1. **Dead sandbox in the P2b worktree (primary).** Every execute call returned `The sandbox ended with an error` from the QuickJS Worker, including for a correct script. Validation still passed, so scripts looked fine in traces while `sandbox_ok` was always false, the Router looped execute three times, and the final text was script tail garbage (`"));`). Root cause: that worktree had no `node_modules` (no `bun install` was ever run there), so the sandbox package resolved from Bun's cache and its Worker failed to start. Proof: in a fresh clone at the P2b tip, the same known script fails before `bun install` and returns `39` for `12 + 27` after it. The P2b numbers were measured under this defect.
2. **Operand generation (secondary, still open).** With the sandbox working, the base model still scores 0/10 on the first 10 route-b arithmetic items under oracle routing. Generated scripts execute correctly but with wrong operands: `BigInt("12") + BigInt("27")` for `12 mas 39`, and `BigInt("")` (empty second operand, which JavaScript evaluates as 0) on most items. Wiring the copy constraint into the eval Router (`guard_arith` arm) does not fix it: constrained decoding still allows the empty literal, and the second operand comes out empty on all 10 items. The base model was not trained on this phrasing, so this is a training-format gap, not a routing or sandbox bug.

Fixes shipped here: a sandbox health probe runs before scoring and aborts the eval if a known script does not execute (`probe_sandbox` in `train/hive_hybrid_eval.py`); `.gitattributes` pins LF line endings for data-gen JSON/JSONL so frozen-set hashes survive Windows checkouts (a CRLF checkout changed the route-b file hash locally); regression tests `train/tests/test_runtime_exec.py` (sandbox roundtrip) and `train/tests/test_hybrid_router_c.py`. Arithmetic accuracy under oracle routing: P2b 0/34 per seed (dead sandbox), P2c model path still 0/34 per seed (working sandbox, wrong operands). The labeled deterministic parser baseline (code-built script from parsed operands, same sandbox) scores 34/34 on route-b and 34/34 on the P2 fresh set. It is a baseline, not model accuracy, and it is excluded from the verdict.

## Monolithic sanity check

The P2b route-b monolithic score of 2.00% is not an eval bug. Breakdown on the P2c run (same harness and checkpoint path as the v3 numbers): math 2.94% / 8.82% / 8.82% and biology 2.94% / 5.88% / 5.88% per seed, arithmetic 0%, and 0% on OOD, ambiguous, and multi-topic. Three structural reasons: 98 of 200 route-b items (OOD, ambiguous, multi-topic) are automatic failures for a model with no abstain route; the 34 arithmetic items are scored as plain text answers, which the monolithic checkpoint does not produce; and the remaining math/biology items are new paraphrases outside the monolithic training templates, so its answers collapse to frequent tokens (`3`, `100`, `2`). The same checkpoint and generation path score 11.90% math and 5.80% biology on the frozen v3 tests (P2b), close to previously published monolithic numbers, which rules out a wrong checkpoint or prompt-format mixup. The 2.00% headline is mostly denominator composition.

## P2c changes

- **OOD guard** (`guard_decision` in `train/hybrid_router.py`): cue rules still win. For no-rule items the learned head may pick an adapter only if its adapter probability mass (math + biology) reaches a threshold tau fit on val; otherwise the route falls back to the better of `base`/`abstain`. No template matching. Fit pool: val rows plus 20 explicit OOD negatives (route `base`), checked disjoint from train/val and both test sets.
- **Confidence fix** (`combined_confidence_for`): tokenless items (abstain, route-only) now score from the router confidence instead of an empty token combo that scored 0 and inverted AUROC in P2b.
- **Arithmetic fix (model path)**: sandbox probe before scoring; copy constraint wired into the eval Router for the `guard_arith` arm.

## Pre-registered criteria vs results

Full arm (`guard_arith`) on route-b, mean of 3 seeds. Same five gates as P2/P2b.

| Criterion | Target | Result | Verdict |
| --- | --- | --- | --- |
| Adapter false-activation on gold `base` or `abstain` | <= 10% | 32.07% | FAIL |
| In-domain routing accuracy | >= 90% | 81.70% | FAIL |
| ECE after val calibration | <= 0.10 | 0.163 routing ECE | FAIL |
| Rule/score disagreement AUROC | >= 0.70 | 0.666 | FAIL |
| No handwritten dataset-template guard | required | not used | PASS |

Overall verdict: **FAIL**. The guard barely moves routing: false activation 32.83% (`p2b_full`) to 32.07% (`guard_arith`), in-domain 82.35% to 81.70%, overall accuracy 69.17% to 69.33%. Fitted tau was 0.70 / 0.55 / 0.60 with val accuracy 73.13% / 74.42% / 77.52% on 387 no-rule val items, but route-b OOD items arrive with high adapter confidence from the learned head, so the guard blocks almost none of them (false activations 130 to 127 across 3 seeds). Val and route-b disagree about what confident looks like; a threshold fit on v2-style val negatives does not transfer.

The confidence fix does work on its own terms: combined-confidence fail AUROC for the guard arms is 0.889 / 0.981 / 0.918 (`guard`) instead of the inverted values P2b produced with the margin dropped, and selective accuracy at coverage 0.50 rises to 53% to 56% from 33% to 36% at coverage 0.80. Routing ECE, the gated quantity, is unchanged in kind because rule-wins items still carry confidence 1.0 on agreement.

## Arms on route-b (mean of 3 seeds)

| Arm | Overall acc | In-domain acc | Adapter false rate | Routing ECE | Disagree AUROC | E2E exact | Arith exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p2b_full | 69.17% | 82.35% | 32.83% | 0.161 | 0.666 | 29.50% | 0% |
| guard | 69.33% | 81.70% | 32.07% | 0.163 | 0.666 | 29.67% | 0% |
| guard_arith | 69.33% | 81.70% | 32.07% | 0.163 | 0.666 | 29.67% | 0% |
| oracle routing | n/a | n/a | n/a | n/a | n/a | 52.33% | 0% |
| monolithic | n/a | n/a | n/a | n/a | n/a | 2.00% | 0% |

Secondary P2 fresh set routing: full arm overall 73.33%, in-domain 86.60% (identical to `p2b_full` in-domain; the guard changes almost nothing there either). V3 routing accuracy is unchanged by the guard (math 81.43% / 73.81% / 60.00%, biology 44.66% / 48.62% / 39.92% per seed), because v3 items mostly fire a cue rule. Deterministic parser baseline (labeled, not model): arithmetic 100% on both sets (34/34 each).

Routing vs knowledge (full arm, route-b, 3 seeds pooled): 184 of 600 decisions are routing errors and 238 have the correct route with a wrong answer. Gold first token never enters the oracle top-5 on 238 of 286 oracle failures (83.22%), the same split as P2b. The guard does not change the knowledge side at all.

## What to fix next

1. The no-rule guard needs training data and a fit pool drawn from the same distribution as deployment OOD prompts, not v2 val rows. Until then, threshold-on-head-confidence guards will keep missing.
2. Arithmetic on new phrasings needs the model trained or constrained at the operand slots; copy constraint alone permits the empty literal. The deterministic baseline shows the ceiling if parsing moves out of the model.
3. Any eval worktree must run `bun install` before scoring; the sandbox probe now enforces this by failing fast.
4. Routing ECE stays above 0.10 because rule-wins confidence is 1.0 on agreement. A calibrated rule confidence (from val rule precision) is the remaining lever for that gate.

## Limits

- Route-b has 200 items; per-family numbers rest on 32 to 34 items per seed.
- Tau was fit per seed on val; val accuracy 73% to 78% already signalled weak transfer before route-b was scored.
- The deterministic baseline parses only the two-operand binary forms present in these sets and says nothing about general arithmetic.
- Traces and logit-lens dumps are developer analysis outputs under `runs/hive-hybrid-router-c/traces/` and are not committed.
