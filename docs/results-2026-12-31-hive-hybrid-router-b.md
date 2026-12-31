# Hive hybrid router iteration P2b: rule-wins policy, arithmetic execute, calibrated confidence

Date: 2026-12-31
Hardware: local NVIDIA RTX 5070. No paid compute. Final evals ran with trace and logit lens on.
Issue: [#58](https://github.com/faku-org/cortex/issues/58).
Pre-registration: P2b comment on #58, posted before the route-b set was built and before any P2b training.
Stack: `exp/hive-hybrid-router-b` on top of `exp/hive-hybrid-router` (P2, PR #76), which is stacked on `feat/hive-audit-trace` (P1, PR #75).

## Question

P2 failed because hybrid disagreement dropped correct cue rules to `base` or `abstain`, and arithmetic items routed to `base` then searched and abstained. P2b tests three separate fixes, one arm each:

1. Rule-wins policy: a high-confidence cue rule wins; the learned head only tie-breaks or handles items where no rule fires. Disagreement never drops to `base`/`abstain` by itself.
2. Arithmetic execute: arithmetic detections go to execute in the QuickJS sandbox directly.
3. Calibration: temperature scaling of combined confidence fit on val, with router margin dropped if val shows it adds nothing.

## Setup

- Base, adapters, monolithic checkpoints: same as P2 (`runs/router-125m-v2-ext`, `runs/hive-v3-expand/*-selective-s{0,1,2}`, `mono-s{0,1,2}`).
- Train/val/head training: same pools and settings as P2. Selection on val only (router temperature, P2 hybrid margin, confidence temperature and margin use).
- New primary set: `data-gen/hive-hybrid-route-b/test.jsonl`, 200 items (math 34, arithmetic 34, biology 34, OOD 34, ambiguous 32, multi-topic 32), built by `data-gen/hive_hybrid_route_b_build.py` with new phrasings. sha256 `26835598a4e57b0862d6d4ff83631fc3f9a5d4e051e2d116089d9e7048481cb5`.
- The first build had 4 exact overlaps with the P2 fresh set (all multi-topic items). Those prompts were replaced and the set was re-frozen before any P2b scoring. Exact overlap with train/val and with the P2 fresh set is 0. Hash unchanged after evaluation.
- The P2 fresh set was already inspected, so it is secondary reporting only. It is never used for selection.
- Arms: `p2_hybrid` (P2 baseline), `policy`, `policy_arith`, `policy_arith_calib` (full arm). Routing is identical for the last three arms; `policy_arith` differs end-to-end by forcing execute, and calib differs only in the confidence score.
- Confidence calibration fit: val end-to-end details on v3 math val (105) plus biology val (105), generated with the policy arm and no lens. On every seed val said dropping the margin was neutral or better (fail AUROC without margin 0.787 / 0.738 / 0.728 vs with margin 0.783 / 0.673 / 0.653), so the margin was dropped and temperature 0.5 / 0.75 / 0.5 was fit by val ECE.
- End-to-end: router-chosen module vs forced oracle vs monolithic, 3 seeds, on route-b and on the frozen v3 math (210) and biology (506) tests for the full arm.
- Traces: 7296 records under `runs/hive-hybrid-router-b/traces/`, not committed. Traces are a developer analysis tool; latency is secondary.
- Wall time 1540 s (25.7 min) on the local RTX 5070, under the 60 min budget. A first attempt was killed by a 600 s shell timeout after seed 0; the completed run above is a clean rerun with the same seeds and settings.
- No H1 `CONTRACT_DOMAINS` strings.

Example traces: [`docs/hive-hybrid-b-examples/`](hive-hybrid-b-examples/) (`correct`, `abstain`, `misroute`).

## Pre-registered criteria vs results

All pass/fail numbers are the full arm (`policy_arith_calib`) on route-b, mean of 3 seeds. Targets are the same five gates as P2.

| Criterion                                                 | Target   | Result                                           | Verdict |
| --------------------------------------------------------- | -------- | ------------------------------------------------ | ------- |
| Adapter false-activation on gold `base` or `abstain`      | <= 10%   | 32.83%                                           | FAIL    |
| In-domain routing accuracy on math + arithmetic + biology | >= 90%   | 82.35%                                           | FAIL    |
| ECE after val calibration                                 | <= 0.10  | 0.161 routing ECE; 0.396 combined-confidence ECE | FAIL    |
| Rule/score disagreement AUROC for misroutes               | >= 0.70  | 0.666                                            | FAIL    |
| No handwritten dataset-template guard                     | required | not used                                         | PASS    |

Overall verdict: **FAIL**. The policy fix works in the direction intended (in-domain routing 53.27% under `p2_hybrid` on the same set rises to 82.35%), but it buys that by sending no-rule OOD items to adapters through the learned head. False activation rises from 2.53% to 32.83%, overall routing accuracy falls from 72.00% to 69.17%, and end-to-end exact match on route-b falls from 45.33% (`p2_hybrid`) to 29.50% (full arm).

## Routing on route-b

| Arm                                     | Overall acc | In-domain acc | Adapter false rate |   ECE | Disagree AUROC |
| --------------------------------------- | ----------: | ------------: | -----------------: | ----: | -------------: |
| p2_hybrid                               |      72.00% |        53.27% |              2.53% | 0.234 |          0.651 |
| policy (= policy_arith = full, routing) |      69.17% |        82.35% |             32.83% | 0.161 |          0.666 |

Per-seed full-arm numbers: in-domain 83.33% / 82.35% / 81.37%; adapter false rate 31.06% / 34.85% / 32.58%; routing ECE 0.207 / 0.094 / 0.183; disagreement AUROC 0.672 / 0.657 / 0.671.

Family accuracy of the full arm (mean of 3 seeds): arithmetic 100%, ambiguous 100%, math 86.27%, biology 60.78%, multi-topic 62.50%, OOD 6.86%.

Why OOD collapses: rule-wins only fires when a cue or arithmetic pattern is present. A plain OOD question has no rule, so the learned head decides alone. That head was trained mostly on in-domain templates, so it assigns most no-rule items to an adapter. Disagreement stops being a safety signal once the rule always wins, which is why the disagreement AUROC stays near 0.67 even though routing changed.

Secondary set (P2 fresh, already seen): full-arm routing in-domain 86.60% vs `p2_hybrid` 53.59%; overall accuracy 73.17% vs 71.83%. The direction matches route-b, but this set was used to design P2b, so it does not count toward the verdict.

## Arithmetic arm

Forcing execute changed nothing end-to-end: `policy` and `policy_arith` both score 29.50% exact on route-b, and all 102 arithmetic items across 3 seeds are `execute_wrong` in every arm, including oracle. Routing was not the arithmetic bottleneck. The base model still has to generate the script, and its operand copy errors (seen in P1 traces at operand probabilities 0.004 to 0.05) produce wrong scripts that the sandbox faithfully evaluates. Fixing arithmetic needs operand-constrained generation or a deterministic parser for detected arithmetic, not a router change.

## Calibration and confidence

Two different confidence quantities failed in two different ways.

Routing confidence (the stored router confidence used for routing ECE): rule-wins items carry confidence 1.0 when rule and head agree, so wrong rule-wins items sit in the top bin. Routing ECE improves from 0.234 (`p2_hybrid`) to 0.161 (full arm) but stays above the 0.10 gate.

Combined end-to-end confidence: the val fit dropped the router margin and picked temperature below 1. On route-b this inverts the score (fail AUROC 0.068 / 0.039 / 0.035, ECE 0.417 / 0.366 / 0.405, selective accuracy at coverage 0.50 of 5.00% / 3.00% / 2.00%). Cause: correct `abstain` and route-only items have no first-token or operand signal, so without the margin their combined score is 0. The val pool contained only v3 math and biology answer items, so the val fit never saw that case. Val selection was correct on its own pool and still wrong for deployment. The uncalibrated P2 combo (with margin) keeps fail AUROC 0.839 / 0.883 / 0.801 and ECE 0.075 / 0.095 / 0.119 on the same traces, but that is the P2 arm, not the pre-registered full arm.

Lesson recorded for the next iteration: calibrate on a val pool with the same item mix as deployment (including abstain and route-only items), and never let a confidence component be undefined-to-zero for a whole class.

## End-to-end

Route-b exact match, mean of 3 seeds: `p2_hybrid` 45.33%, `policy` 29.50%, `policy_arith` 29.50%, oracle 52.33%, monolithic 2.00%. Per seed the full arm scores 31.00% / 27.50% / 30.00% against oracle 53.00% / 51.50% / 52.50%. Paired full-vs-oracle CI per seed is about -0.22 to -0.24, and full-vs-monolithic about +0.25 to +0.30: the routed system beats the monolithic model clearly and loses to oracle routing clearly.

V3 tests, full arm (mean of 3 seeds): math routing accuracy 71.94%, exact 11.11% vs oracle 15.24% vs monolithic 11.90%; biology routing accuracy 44.47%, exact 6.46% vs oracle 13.57% vs monolithic 5.80%. Biology routing on v3 is much weaker than on route-b biology items (60.78%), consistent with the head relying on cue words that v3 phrasings often lack.

## Trace failure analysis (all route-b failures, 3 seeds)

Full-arm failures: 423 of 600 decisions. Taxonomy: correct route, wrong answer 136; adapter false activation 130; execute wrong 102; wrong adapter 54; abstain sent to base 1. `p2_hybrid` on the same items fails differently: in-domain sent to base 102, execute wrong 102, in-domain abstain 41, correct route wrong answer 58, abstain sent to base 15, adapter false activation 10.

Routing vs knowledge, full arm: 185 of 600 are routing errors. Separately, 238 items have the correct route and a wrong answer. On oracle-routed wrong answers (286), the gold first token never entered the top-5 on 238 (83.22%) and entered the top-5 on 48, mostly at layer 11 (19) or layer 8 (10). So even perfect routing leaves most of the current error in place: the knowledge is not in the model readout at any layer. Routing fixes at most the 185 routed items, and the P2b policy converts many of those into false activations instead.

Confidence correct vs wrong (full arm, route-b): router margin mean 0.532 on correctly routed items vs 0.413 on misroutes. First-token probability is higher on wrong answers than on correct ones (0.566 vs 0.390) and entropy is lower (2.77 vs 4.15), the same overconfidence pattern seen in P1 and P2: when the model answers wrongly it usually answers confidently, and the low-probability operand cases are concentrated in execute items.

## What to fix next

1. No-rule items need their own guard: when no cue fires, the learned head must be allowed to choose `base`/`abstain` with a calibrated threshold fit on a deployment-like val pool. Rule-wins alone trades one failure for another.
2. Arithmetic: parse detected arithmetic deterministically into the sandbox call, or constrain operand tokens during script generation. Routing to execute is already correct; generation is the broken step.
3. Confidence: fit calibration on a mixed val pool that includes abstain and route-only items, and keep a defined score for every class.
4. Knowledge errors dominate what remains (gold never in top-5 on 83% of oracle failures). Routing work cannot fix those; they belong to data and adapter training phases.

## Limits

- The learned head and calibration were selected on v3 val pools whose mix differs from route-b; that mismatch is itself one of the findings.
- Route-b has 200 items; per-family numbers rest on 32 to 34 items per seed.
- Lens readouts are local projections, not causal proof. Gold-never-in-top-5 means the readout never surfaces the gold token; it does not prove the information is absent from every representation.
- Traces and logit-lens dumps are developer analysis outputs under `runs/hive-hybrid-router-b/traces/` and are not committed.
