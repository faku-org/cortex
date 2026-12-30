# Hive H1 verification artifacts

Committed JSON outputs behind `docs/results-2026-12-30-hive-h1.md`. Paths mirror
the local `runs/` layout used during the experiments. Models and checkpoints are
not committed; only metrics, summaries, router calibrations and per-seed eval
outputs.

- `baseline-eval.json`: starting checkpoint `router-125m-v2-ext` evaluated with
  the same no-grammar batched pipeline.
- `h1-original/s{0,1,2}-*`: original H1 modular/monolithic evals, training
  summaries, router summaries and calibration for seeds 0, 1, 2.
- `follow-up/step1-action-bypass/`: frozen-base action path ablation.
- `follow-up/step2-gate-v1/`: first 3-class gate with conflicting labels.
- `follow-up/step2b-gate-v2/`: corrected 3-class gate (math=theory,
  biology=biology, other=replay) without contract guard.
- `follow-up/step2c-contract-guard/`: final guarded modular eval on expanded
  data, seeds 0, 1, 2.
- `follow-up/step3-data-expanded/`: expanded-data train summaries and domain
  evals for modular and monolithic arms.
- `follow-up/step4-rank64/`: rank 64 adapter train summaries and evals.
- `smoke/`: legacy smoke runs (rank 8 defaults, 2-class router) and final-config
  smoke runs (rank 32 / 3-class gate).
- `phase2-summary.json`, `phase2b-summary.json`, `phase2b-ext-diagnostics.json`,
  `phase3-summary.json`, `phase3-error-taxonomy.json`, `phase4-summary.json`,
  `phase5-summary.json`: aggregated phase reports. `phase3-error-taxonomy.json`
  is the legacy pre-expansion seed 0 taxonomy (original adapter), not the
  expanded adapter.
- `router-gaps-per-seed.json`: per-seed domain accuracy and oracle gap for
  expanded data, with the guard caveat that `router_gap` is not informative
  under the contract guard.
- `theory-diagnosis/`: D1 per-example theory predictions on train/val/test for
  expanded math adapters forced and expanded monolithic B, all 3 seeds; D1-D3
  `summary.json`; and D4 theory-only rank 32 run/eval artifacts. See
  `theory-diagnosis/README.md`.
