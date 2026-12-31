# Hive hybrid router with confidence and a no-adapter option

Date: 2026-12-31
Hardware: local NVIDIA RTX 5070. No paid compute. Final evals ran with trace and logit lens on. Wall time 942 s (15.7 min), under the 60 min GPU budget.
Issue: [#58](https://github.com/faku-org/cortex/issues/58).
Pre-registration: [comment on #58](https://github.com/faku-org/cortex/issues/58#issuecomment-8244674906), before training.
Stacked on P1 traces: `feat/hive-audit-trace`.

## Question

Can a hybrid router (syntax and dependency rules, plus a cheap learned score on frozen base hidden states, plus `base` and `abstain`) keep adapters off out-of-domain prompts and still send in-domain questions to the matching module, without the H1 handwritten `CONTRACT_DOMAINS` template guard?

Baselines already on record: the previous learned gate sent 64.5% of external prompts to an adapter. H1 router domain accuracy 99.87% was measured on internal prompts only.

## Setup

- Base: `runs/router-125m-v2-ext/ckpt/best.pt`.
- Adapters and monolithic checkpoints: `runs/hive-v3-expand/{math,bio}-selective-s{0,1,2}` and `mono-s{0,1,2}`.
- Train: Hive v3 math and biology train splits, v2 arithmetic/codemode/hechos train as `base` (900 rows), plus 26 synthetic `abstain` prompts. n_train = 3432.
- Select: matching val splits plus 8 synthetic `abstain` prompts. n_val = 546. Temperature and hybrid margin fit on val only.
- Fresh held-out set: `data-gen/hive-hybrid-route/test.jsonl`, 200 items. Families: math 34, arithmetic 34, biology 34, OOD 34, ambiguous 32, multi-topic 32. sha256 `8342a3ccf13f0d791ca6a8cdd9fccbd09358efe3095f6b5bbd25644bb4da4d2b`. Hash unchanged after evaluation.
- The first freeze (`7a9aeae7c2e545ec846567533fff56089f885d53f8fed924292eeb7fae26f2ce`) had three exact overlaps with synthetic val negatives (`sigue`, `despues`, `mmm`). Those items were replaced and the set was re-frozen before training. Train/val exact overlap with the scored set is 0.
- Arms: (a) rules only, (b) 4-class linear head on last-token hidden states, (c) hybrid. Hybrid keeps a rule `abstain`. Otherwise disagreement or margin below the val-selected threshold falls back to `base` if either side chose `base`, else `abstain`.
- Learned head: 3 seeds, 400 steps, frozen features. Best val accuracy 76.4% / 76.7% / 79.5%. Selected temperature 2.75 / 3.50 / 3.00. Selected hybrid margin 0.05 on every seed. Val hybrid accuracy stayed near 48-49%.
- End-to-end: hybrid-chosen module vs forced oracle module vs monolithic, 3 seeds, on the fresh set and the frozen v3 math (210) and biology (506) tests. Exact match after accent folding. OOD items have no gold answer; fresh exact totals include routing credit on those 34 items. Scorable fresh exact match excludes OOD.
- Confidence: min of router margin, first-token probability, `1/(1+entropy)`, and for execute the minimum operand-token probability.
- Final evals wrote `hive.audit.trace` v1 records with logit lens. 8244 records, 0 schema errors, 7352 lens dumps. Traces stay under `runs/hive-hybrid-router/traces/` and are not committed. Traces are a developer analysis tool, not a serving feature.
- No H1 `CONTRACT_DOMAINS` strings.

Example traces: [`docs/hive-hybrid-examples/`](hive-hybrid-examples/).

## Pre-registered criteria vs results

All pass/fail numbers are hybrid arm (c) on the fresh set, mean of 3 seeds.

| Criterion                                                 | Target   | Result        | Verdict |
| --------------------------------------------------------- | -------- | ------------- | ------- |
| Adapter false-activation on gold `base` or `abstain`      | <= 10%   | 2.27% (3/132) | PASS    |
| In-domain routing accuracy on math + arithmetic + biology | >= 90%   | 53.59%        | FAIL    |
| ECE after val calibration                                 | <= 0.10  | 0.301         | FAIL    |
| Rule/score disagreement AUROC for misroutes               | >= 0.70  | 0.658         | FAIL    |
| No handwritten dataset-template guard                     | required | not used      | PASS    |

The hybrid router meets the serving constraint on adapter leakage. It misses in-domain routing, calibration, and the disagreement AUROC gate. Overall verdict: **FAIL**.

## Routing on the fresh set

| Arm     | Overall acc | In-domain acc | Adapter false rate |   ECE | Disagree AUROC |
| ------- | ----------: | ------------: | -----------------: | ----: | -------------: |
| Rules   |      78.50% |        70.59% |              6.06% | 0.215 |          0.500 |
| Learned |      39.17% |        42.16% |             67.93% | 0.298 |          0.865 |
| Hybrid  |      71.83% |        53.59% |              2.27% | 0.301 |          0.658 |

Hybrid family accuracy, mean of 3 seeds: arithmetic 100%, OOD 100%, ambiguous 93.75%, multi-topic 78.13%, math 32.35%, biology 28.43%.

Rules alone already keep most OOD and arithmetic items off adapters, and they beat hybrid on in-domain accuracy. The learned head alone repeats the old failure: 67.9% adapter false activation, close to the 64.5% external-gate number. Hybrid then treats rule/score disagreement as a reason to leave the domain adapters. On seed 0 that policy sent 113/200 items through the uncertainty fallback. Fresh math and biology items often have a domain cue, so the rule picks the adapter, the learned head disagrees, and hybrid abstains or falls back to base.

The learned head is also weak on this set. Fresh paraphrases do not look like the v3 train templates. Seed 0 learned probabilities on `¿Como se llama el poligono de cinco lados?` were biology 0.894 and math 0.069. The rule correctly said math. Hybrid abstained.

## Calibration and selective answering

Hybrid routing confidence is poorly calibrated. Low-confidence bins often contain correctly routed OOD and arithmetic items, because uncertainty fallback to `base` is the right route and the stored confidence is the learned margin. High-confidence bins are better: seed 0 bin 0.9-1.0 has n=27, accuracy 0.889, mean confidence 0.984.

Combined end-to-end confidence on the fresh hybrid path, mean of 3 seeds:

| Metric                                         |  Value |
| ---------------------------------------------- | -----: |
| AUROC of low confidence vs verifier failure    |  0.619 |
| Selective accuracy at coverage 0.80            | 45.00% |
| Selective accuracy at coverage 0.50            | 52.00% |
| Fresh hybrid exact match at full coverage      | 45.67% |
| ECE of combined confidence vs verifier success |  0.206 |

Low confidence is a weak predictor of verifier failure. Dropping to 50% coverage raises exact match by only a few points. The first-token and operand signals from P1 remain useful local diagnostics. They do not rescue routing calibration here.

Seed 0 hybrid routing reliability bins:

| Bin     |   n | Accuracy | Mean confidence |
| ------- | --: | -------: | --------------: |
| 0.0-0.1 |  22 |    0.636 |           0.051 |
| 0.1-0.2 |  17 |    0.765 |           0.148 |
| 0.2-0.3 |  18 |    0.500 |           0.252 |
| 0.3-0.4 |  20 |    0.600 |           0.353 |
| 0.4-0.5 |  23 |    0.870 |           0.463 |
| 0.5-0.6 |  11 |    0.727 |           0.555 |
| 0.6-0.7 |  23 |    0.478 |           0.656 |
| 0.7-0.8 |  23 |    0.870 |           0.744 |
| 0.8-0.9 |  16 |    0.688 |           0.840 |
| 0.9-1.0 |  27 |    0.889 |           0.984 |

## End-to-end

Mean of 3 seeds. Fresh exact match includes OOD routing credit for hybrid and oracle. Monolithic has no abstain route, so ambiguous and multi-topic items score 0.

| Set                       |                          Hybrid |       Oracle module |       Monolithic |
| ------------------------- | ------------------------------: | ------------------: | ---------------: |
| Fresh exact, all 200      |                          45.67% |              54.83% |            4.50% |
| Fresh exact, scorable 166 | seed 0/1/2: 33.7 / 34.9 / 34.9% | 45.8 / 44.6 / 46.4% | 4.8 / 5.4 / 6.0% |
| v3 math test              |                           1.27% |              15.24% |           11.90% |
| v3 biology test           |                           0.99% |              13.57% |            5.80% |

Paired 95% bootstrap CIs, hybrid minus oracle, fresh all-200: seed 0 -10.0 pt [-14.5, -6.0], seed 1 -8.0 pt [-11.5, -4.5], seed 2 -9.5 pt [-13.5, -5.5].

Forced-adapter v3 scores match the published selective-adapter range (math about 15%, biology about 14%). Hybrid v3 routing accuracy is 12.9-21.0% on math and 10.3-13.4% on biology. The v3 paraphrases rarely hit the cue lists, so hybrid usually leaves the adapters off. Forced-adapter numbers stay lab numbers until the router can find those items.

Hybrid beats monolithic on the fresh set because abstain is available. Fresh arithmetic routing is 100% `base`, but the base runtime then chose `search` on 90/102 traced arithmetic queries and finished in `abstain`. All 102 arithmetic end-to-end checks failed. Hybrid still trails the oracle module on every split.

## Example traces

1. Correct route, `hyroute-biology-000`. Prompt asks for the organelle that makes ATP. Rule and learned score agree on biology. The biology adapter answers `ribosoma` instead of `mitocondria`. Routing is right. Generation is wrong. First answer token `rib` has p=0.539 and entropy 2.77.
2. Abstain, `hyroute-ambiguous-000`, prompt `dia hoy`. Rule abstains because the prompt has two tokens or fewer. Learned score also abstains (p=0.984).
3. Misroute, `hyroute-math-003`. Prompt asks for the five-sided polygon. Rule says math. Learned score says biology with margin 0.824. Hybrid abstains.

Every example writes the decision reason into the P1 `hive.audit.trace` v1 record. All 3 records validate.

## Trace-driven failure analysis

Final evals ran with trace and logit lens enabled. The summary below aggregates every hybrid, oracle, and monolithic record on the fresh set and the frozen v3 tests, 3 seeds. That is 2748 records per arm. Full JSONL stays in `runs/hive-hybrid-router/traces/`.

### Error taxonomy, hybrid arm

| Failure class                 | Count | Share of 2451 hybrid failures |
| ----------------------------- | ----: | ----------------------------: |
| In-domain item sent to `base` |  1668 |                         68.1% |
| Correct route, wrong answer   |   305 |                         12.4% |
| In-domain item abstained      |   343 |                         14.0% |
| Arithmetic path failed        |   102 |                          4.2% |
| Gold `abstain` sent to `base` |    18 |                          0.7% |
| Adapter false activation      |     9 |                          0.4% |
| Wrong adapter                 |     6 |                          0.2% |

On v3 biology, 1133/1518 items went to `base`. On v3 math, 445/630 went to `base`. Fresh math and biology misses are split between `base` and `abstain`. Adapter leakage is rare: 9 hybrid failures.

Oracle failures are almost all generation: 2015 wrong answers and 102 arithmetic misses. The forced adapter still fails most v3 items. Routing is not the only ceiling.

### Where the gold token enters the lens top-5

At the first answer position, the gold first token is counted as present if it appears in a layer top-5. Otherwise the item is `never`.

| Slice                               | n with gold | Never in top-5 | First appears at layer 11 |
| ----------------------------------- | ----------: | -------------: | ------------------------: |
| Hybrid, correct route, wrong answer |         305 |    205 (67.2%) |                        22 |
| Oracle, wrong answer                |        2015 |   1405 (69.7%) |                       119 |
| Oracle, all answered gold items     |        2544 |   1598 (62.8%) |                       155 |
| Mono, wrong answer                  |        2366 |   1890 (79.9%) |                       148 |

On oracle failures that do recover the gold token, the first hit is usually late: layers 7-11 hold most of the non-never mass. The adapter often never ranks the gold token in the stored top-5. That matches the P1 reading that late layers can lock a wrong prefix.

### Router margin and first-token entropy

Hybrid router margin barely separates routing success from failure: mean 0.438 on correct routes vs 0.421 on misroutes. Median is 0.394 vs 0.404. Margin is not a useful uncertainty signal on this set.

First-token stats on answered items with a gold answer, excluding OOD route-only items:

| Slice                               |    n | Mean first-token p | Mean first-token entropy |
| ----------------------------------- | ---: | -----------------: | -----------------------: |
| Hybrid, correct answer              |   30 |              0.675 |                     2.08 |
| Hybrid, correct route, wrong answer |  407 |              0.481 |                     3.23 |
| Oracle, correct answer              |  337 |              0.666 |                     2.16 |
| Oracle, wrong answer                | 2117 |              0.446 |                     3.67 |

Wrong answers have lower first-token probability and higher entropy than correct answers. The gap is real and still too small to make selective answering strong. Fresh hybrid selective accuracy only moves from 45.67% at full coverage to 52.00% at 50% coverage.

### What to fix next

1. Stop treating every rule/score disagreement as a reason to drop the adapter. On this set the learned head often disagrees with a correct cue rule, and hybrid then sends the item to `base` or `abstain`.
2. Train the learned head on paraphrases. Internal val accuracy near 76-79% does not transfer to the fresh set or to v3 test wording.
3. Keep adapter answer quality as a separate problem. Even oracle routing leaves most gold tokens absent from the first-answer top-5.
4. Force the arithmetic path to `execute` after the hybrid router chooses `base`. The current base runtime often searches, then abstains, on `Necesito el total de A mas B`.
5. Do not use router margin as the main confidence gate. First-token probability and entropy separate correct and wrong answers better than margin separates routes.

## Main failure mode

The hybrid policy treats disagreement as a reason to withhold the adapter, and the learned head often disagrees on fresh in-domain wording. Rules alone already route 70.6% of in-domain items. Hybrid drops that to 53.6% because a correct rule plus a wrong learned score becomes `abstain` or `base`. The same cue gap almost never activates adapters on the frozen v3 tests, so end-to-end hybrid accuracy there is about 1%.

Adapter leakage is no longer the blocker on this fresh set. In-domain recall is.

## Limits

- Fresh items were written by hand and are short. They are disjoint from train templates. They are still a small routing probe.
- Rules use cue lists. Those lists were not expanded after seeing fresh scores.
- ECE uses the hybrid confidence field, which mixes learned max-probability on agreement with learned margin on fallback.
- v3 exact match here is accent-folded string match, close to the published verify numbers and not a new adapter eval.
- Combined confidence AUROC is measured on verifier success, which mixes routing errors and adapter answer errors.

## Reproduce

```powershell
train/.venv/Scripts/python.exe train/hive_hybrid_eval.py --device cuda --seeds 3 --e2e-seeds 3 --audit-trace --audit-lens
```

The eval reads checkpoints from `E:\Proyectos\faku-org\cortex\runs`. Fresh-set construction: `data-gen/hive_hybrid_route_build.py`.

## P2b addendum (2026-12-31, same day)

Iteration branch `exp/hive-hybrid-router-b` retests the hybrid router with a rule-wins policy, arithmetic forced to execute, and val-calibrated combined confidence, on a new frozen 200-item set (`data-gen/hive-hybrid-route-b/`, sha256 `26835598a4e57b0862d6d4ff83631fc3f9a5d4e051e2d116089d9e7048481cb5`). Same five pre-registered gates. Full write-up: [`docs/results-2026-12-31-hive-hybrid-router-b.md`](results-2026-12-31-hive-hybrid-router-b.md).

Verdict: FAIL again. In-domain routing rose from 53.27% to 82.35% on the new set, but adapter false activation rose from 2.53% to 32.83% because no-rule OOD items fall through to the learned head. Forcing execute changed nothing (all 102 arithmetic items per seed set are execute-wrong, including oracle). The val-fit calibration inverted combined confidence on the new set because the val pool had no abstain or route-only items. The P2 numbers above are unchanged; this addendum does not revise them.
