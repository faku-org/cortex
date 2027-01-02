# LoRA sanity checks and arithmetic copy constraint (2026-12-31)

Status: Phase 0 and Phase 1 pre-registration written before any Phase 1 GPU run.
Phase 2 (arithmetic copy constraint) not started; it waits for approval after Phase 1.
Branch: `exp/lora-sanity`. Base checkpoint for every run below:
`runs/router-125m-v2-ext/ckpt/best.pt` in the main checkout, read only.
All runs are local on the RTX 5070 in the worktree venv. No routing, gate,
data generator, frozen set, or base checkpoint is modified by this work.

## Phase 0: LoRA implementation map (read only, nothing changed)

Core implementation is `train/adapter.py` (`LoRALinear`, `add_lora`,
`save_adapter`, `load_adapter_state`, `apply_adapter`, `merge_lora`).
The H1 trainer calls `add_lora` for the modular arm in
`train/hive_h1_train.py`. Inference loads a base model and applies a saved
adapter in `train/hive_h1_eval.py` (`_load_adapter_model`, reused by
`train/hive_h1_theory_diag.py`) and in a duplicate helper in
`train/hive_hybrid_eval.py`.

Measured spec from code and from the saved D4 adapter file:

- Targets: `qkv`, `proj`, `fc`, `out` on all 12 blocks (hidden 768).
- Rank and alpha: library defaults 8 and 16. D4 config: rank 32, alpha 64.
  Scaling is `alpha / rank` (2.0 in both cases).
- Forward: `y = W x + scaling * (dropout(x) @ A.T @ B.T)`, with the LoRA
  path computed in float32 and cast back to the output dtype.
- Init: A kaiming uniform with `a = sqrt(5)`, B zeros. A fresh adapter is
  therefore the exact identity.
- Dropout: LoRA dropout is a constructor argument, 0.0 in the D4 config.
  Base model config dropout is also 0.0.
- Freezing: `add_lora` sets every base parameter to `requires_grad=False`
  before wrapping, and `LoRALinear` freezes the wrapped layer again.
  The only exceptions are the optional selective-row or full tied-embedding
  modes, which unfreeze embedding parameters after `add_lora`.
- Optimizer (D4 case, embed mode `none`): AdamW betas (0.9, 0.95) over the
  `requires_grad` parameters only, which is exactly the 96 LoRA tensors
  (4,718,592 params). Weight decay 0.01 on dim >= 2 tensors, 0.0 otherwise.
  Grad clip 1.0 over the same parameter list. With an embed mode, embedding
  parameters form a separate group at the embed learning rate.
- Loss masking: `to_xy` in `train/sft_format.py` shifts next-token targets
  and takes the per-position weight from `mask[i+1]`. Prompt tokens have
  weight 0. Injected `<|result|>` content has weight 0. Padding weight 0.
  The action position is overwritten with `action_weight` (2.0 in training).
  The fast trainer computes logits only at positive-weight positions.
- Inference application: hooked, not merged. The base checkpoint is loaded,
  each target `nn.Linear` module object is replaced by a `LoRALinear`, the
  saved LoRA tensors (and a wte payload if present) are copied in, and the
  model runs in eval mode through `forward` or `forward_cached`.
  `merge_lora` exists but has no caller in `train/`.

Lines that look wrong (recorded in Phase 0, not fixed):

1. `apply_adapter` does not pass the saved dropout to `add_lora` (always 0.0
   on load) and uses `cfg.get("rank") or 8` style silent defaults.
   `adapter_config` also omits dropout. No effect for D4 (dropout 0.0, eval
   mode), wrong for train-after-load.
2. With B = 0, the gradient wrt A is exactly zero on the first backward pass
   while the gradient wrt B is nonzero. Standard zero-B LoRA, but a naive
   one-step gradient check would false-fail for A.
3. `merge_lora` has no caller and does not fold a wte payload. A
   merged-vs-unmerged comparison is valid for LoRA-only adapters (such as
   D4, which has no wte payload), not in general.
4. In current `hive_h1_train.py`, the fast-trainer compile default can
   override `train.compile=false` from the config. The saved D4 config does
   not record trainer path or compile (see D4 section below), so Phase 1
   pins both explicitly per run.
5. `load_adapter_state` checks key sets only, with no shape check before
   `copy_`. Low risk for adapters written by `save_adapter`.

No transpose, sign, or scaling error was found in the core forward algebra
by reading. The merged weight delta `(B @ A) * scaling` matches the hooked
forward.

## D4 checkpoint question (settled from saved artifacts, before Phase 1 runs)

D4 run `hive-h1-d4-theory24-s0` (main checkout `runs/`, read only):

- `summary.json`: 300 steps completed, `best_step` 50, `best_val` 4.6070,
  elapsed 39.77 s. No crash. Training ran the full 300 steps.
- `metrics.jsonl` val lines: step 50 metric 4.6070 (theory 7.6970,
  arithmetic 1.5170), then 5.4196, 5.7828, 6.4546, 7.1126, 7.1767 at steps
  100 to 300. Validation worsened monotonically after step 50.
- Save logic: `adapter.pt` is written only when the val metric improves
  (best checkpoint), so it holds step 50. `adapter-last.pt` is written by
  the periodic last-checkpoint saver, including at the final step, so it
  holds step 300. An early save or crash is ruled out by the summary and
  by both files existing with different expected content.
- Which checkpoint the 0/24 eval used: both. The saved eval JSONs
  `docs/hive-h1-results/theory-diagnosis/d4-theory24-eval.json` (adapter.pt,
  step 50: train exact 0/24, train token loss 1.4805, val token loss
  7.6970) and `d4-theory24-last-eval.json` (adapter-last.pt, step 300:
  train exact 0/24, train token loss 1.2279, val token loss 10.2877) were
  both produced and both reported in the D4 table. The step-50 adapter is
  therefore not the sole evidence; the final-step adapter also scored 0/24.
- Trainer and compile for D4: file times put the D4 training run at
  2026-12-30 13:29. The selective-rows commit landed 15:24 and the fast
  trainer commit 17:13 the same day, both after D4. At D4 time the trainer
  was the pre-fast-trainer version, compile was applied only if
  `train.compile` was true, and the D4 config sets it to false. Conclusion:
  D4 used the legacy (standard) trainer path with compile off. The fast
  trainer compile override did not exist for D4, so no extra compile-on
  explanation is needed. Phase 1 pins legacy plus no-compile to match D4
  conditions exactly, and records both settings from each run's saved
  `config.json` / `summary.json`.

Phase 1 re-evaluates both D4 checkpoints (step 50 and step 300) with the
current eval helper before the new runs, and compares against the saved
JSON numbers above.

## Phase 1 pre-registration (pass/fail fixed before running)

Common pins for every Phase 1 training run unless a check says otherwise:
`hive_h1_train.py` with `configs/hive-h1/modular-math.json`, seed 0,
`--legacy-trainer --no-compile`, batch 8, grad accum 2, max_len 128,
action_weight 2.0, theory_ratio 1.0, warmup 20, weight decay 0.01,
rank 32, alpha 64, targets `qkv proj fc out`, embed mode `none` (config
default), device cuda, dtype bf16 autocast in the trainer. Trainer path and
compile setting are read back from each run's saved config and reported per
run. Init checkpoint and data dirs point at the main checkout read only
(the worktree has no generated `out-v2`/`out-bio` data and no `runs/`).
Run outputs go to the worktree `runs/` directory (gitignored).

Learning-rate schedules: `min_lr` is set to peak_lr / 10 in every run
(1e-4 for peak 1e-3, 5e-6 for peak 5e-5), matching both the D4 config
(1e-3 / 1e-4) and the monolithic config (5e-5 / 5e-6). This avoids an
inverted cosine when only the peak LR changes.

### Check 1: zero-init identity

Fresh rank-32 adapter on the base model, eval mode, float32, no autocast.
Five theory prompts (first five q0 questions from `math_data.THEORY`),
full-sequence logits per prompt.
Pass: `torch.equal` true and max abs diff exactly 0.0 on all five prompts.

### Check 2: gradients and frozen base

Same wrapped model, train mode, float32. One theory sample
(`theory_sample` for the first q0 prompt), legacy collate
(`collate_fixed`, action_weight 2.0), `weighted_loss` from `sft.py`,
one backward pass. Base parameters are snapshotted to CPU clones before
any optimizer step.
Pass, all required:

- Step 1 backward: every B tensor grad is present with norm > 0.
- Step 2 backward (after one AdamW step at the trainer schedule lr for
  step 0: decay group weight decay 0.01, betas 0.9/0.95, grad clip 1.0):
  every A tensor grad is present with norm > 0, and every B tensor grad
  norm > 0.
- At every backward: no base parameter has a grad (all `grad is None`).
- After 5 optimizer steps on the same sample: every base parameter is
  bit-identical to its snapshot (`torch.equal` per tensor).

Expected by design: A grads are exactly zero at step 1 (B = 0 at init).

### Check 3: application at inference, merged vs unmerged

After the 5 steps from check 2, eval mode, float32, same five prompts.

- Adapter-on vs adapter-off (base logits recorded before `add_lora`):
  pass if max abs logit diff > 0 on at least one prompt. Record per-prompt
  max and mean abs diff.
- Merged vs unmerged: `merge_lora` applied in place after recording the
  unmerged logits. Pass if max abs diff < 1e-4 on every prompt (float32
  reassociation between `(W + delta) x` and `W x + delta x` paths is not
  expected to be bit-exact). Record the actual max diff and argmax
  agreement per prompt.

### Check 4: overfit one theory example

One theory train example (`theory_train_limit` 1, the first train row from
`load_domain_data`), rank 32, alpha 64, seed 0, max_steps 500,
eval_interval 50, ckpt_interval 100. Two runs: peak lr 1e-3 (min 1e-4) and
peak lr 5e-5 (min 5e-6). Both legacy trainer, no compile (D4 conditions).

Pass (per run): the final-step checkpoint `adapter-last.pt` (step 500),
evaluated with `hive_h1_theory_diag.py --mode eval-theory` at
`theory_train_limit` 1, gives train exact 1/1 and train token loss < 0.1
(token loss with action_weight 1.0, the D4 eval convention).
The best-val checkpoint `adapter.pt` is evaluated and reported as
secondary evidence; it does not count as the primary pass.

### Check 5: overfit 24 theory examples (only if check 4 passes)

Runs only if at least one check 4 run passes. Better LR selection, fixed
now: among passing LRs, the one with lower step-500 train token loss; tie
break to lr 1e-3. Setup: `theory_train_limit` 24, theory_ratio 1.0,
max_steps 300 (D4 length), better peak lr and its min_lr, everything else
as check 4. Report in the D4 table format for both checkpoints
(`adapter.pt` best-val and `adapter-last.pt` final): train exact n/24,
train token loss, val exact n/24, val token loss. Val exact and val loss
come from the same eval-theory helper (24 val theory examples).

### Stop rules

- Any check 1-3 failure: record measured values, identify the cause from
  the failing quantities, propose the minimal fix in this doc, and stop.
  No broader sweep.
- Check 4 failure on both LRs: stop. No check 5, no LR sweep.
- Check 5 runs only under the rule above.

## Phase 1 results

All Phase 1 runs used the legacy trainer path with compile off, read back
from each run's saved `config.json` (`trainer: {path: legacy, compile:
false}`). Run ids: `lora-sanity-c4-lr1e-3-s0`, `lora-sanity-c4-lr5e-5-s0`
(check 5 did not run, see below). Checks 1-3 ran in float32 without
autocast, as pre-registered.

| Check                              | Result          | Key measured values                                                                                                                                                                                                                                                                                        |
| ---------------------------------- | --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Zero-init identity              | PASS            | `torch.equal` true, max abs diff 0.0 on all 5 prompts                                                                                                                                                                                                                                                      |
| 2. Gradients, frozen base          | PASS            | Step 1: B grad norms 0.549 to 17.56 (all 48 tensors nonzero), A grads exactly 0. Step 2: A grad norms 0.0157 to 0.538 (all nonzero), B 0.447 to 13.32. No base parameter had a grad at steps 1-5. All base parameters bit-identical after 5 steps. Single-sample loss 11.1499 to 7.2267 over those 5 steps |
| 3. Application, merged vs unmerged | PASS            | Adapter-on vs adapter-off max abs logit diff 6.18 to 9.45 per prompt after 5 steps. Merged vs unmerged max abs diff 3.62e-05 overall (criterion was < 1e-4), argmax agreement 1.0 on all 5 prompts                                                                                                         |
| 4. Overfit 1 example, 500 steps    | FAIL (both LRs) | See table below. Final token loss 1.1392 at lr 1e-3 and 1.1420 at lr 5e-5, exact 0/1 both. Criterion was exact 1/1 and loss < 0.1                                                                                                                                                                          |
| 5. Overfit 24 examples             | SKIPPED         | Gate: check 4 did not pass on either LR, so check 5 did not run                                                                                                                                                                                                                                            |

D4 re-evaluation (both checkpoints, current eval helper): reproduced the
saved numbers exactly (diff 0.0 on all four token losses). Step 50
(`adapter.pt`): train exact 0/24, train token loss 1.4805, val exact 0/24,
val token loss 7.6970. Step 300 (`adapter-last.pt`): train exact 0/24,
train token loss 1.2279, val exact 0/24, val token loss 10.2877.

Check 4 detail (legacy trainer, no compile, seed 0, rank 32, alpha 64,
500 steps, 1,024,000 tokens seen, about 56 s and 2.15 GB peak VRAM each):

| Peak lr (min lr) | Best-val step | Final (`adapter-last`) train exact | Final train token loss | Best-val ckpt train exact / loss | Final val exact / loss (24) |
| ---------------- | ------------- | ---------------------------------- | ---------------------- | -------------------------------- | --------------------------- |
| 1e-3 (1e-4)      | 50            | 0/1                                | 1.1392                 | 0/1 / 1.1479                     | 0/24 / 14.2649              |
| 5e-5 (5e-6)      | 100           | 0/1                                | 1.1420                 | 0/1 / 1.4623                     | 0/24 / 9.7007               |

Trainer train loss (action_weight 2.0) plateaued identically for both
LRs: lr 1e-3 reached 1.1136 at step 50 and was still 1.1018 at step 500;
lr 5e-5 reached 1.4224 at step 100, 1.1112 at step 300, and 1.1070 at
step 500. The example is the first theory train row (primo, q0). Final
greedy generation at lr 1e-3:
`Un número yako es un entero mayor que 1 que solo esRy| por 1 y por sí mismo.`
Gold:
`Un número primo es un entero mayor que 1 que solo es divisible por 1 y por sí mismo.`

### Cause of the check 4 failure (measured, eval only)

Per-token cross-entropy of the lr 1e-3 final adapter on that one example
(30 weighted positions, bf16 eval path, as in the eval helper). Base model
mean CE on the same positions is 11.1174. The adapted model memorized
almost everything: 26 of 30 positions sum to CE 0.29 total. Four positions
sum to 33.89 of the 34.18 total:

| Position | Gold token | CE     | p(gold) | Nearest other frozen wte row (base checkpoint) | Cosine   | Diff norm |
| -------- | ---------- | ------ | ------- | ---------------------------------------------- | -------- | --------- |
| 18       | ` prim`    | 8.2674 | 0.00026 | ` banter`                                      | 0.999957 | 0.0287    |
| 23       | `ero`      | 6.6135 | 0.00134 | ` bount`                                       | 0.999701 | 0.1078    |
| 30       | ` div`     | 9.0482 | 0.00012 | ` denim`                                       | 0.999988 | 0.0156    |
| 31       | `isible`   | 9.9588 | 0.00005 | ` accommodations`                              | 1.000000 | 0.0032    |

Gold row norms are 2.90 to 3.11. The final LayerNorm gain in the base
checkpoint has norm 61.336 (RMS gain times sqrt(768)), so the typical
final hidden norm is about 61 and the logit gap against the nearest clone
row is at most roughly hidden_norm times diff_norm: about 1.8, 6.6, 1.0,
and 0.2 nats for the four rows above. Reaching p(gold) near 1 against a
clone needs a gap well above that. With the tied embedding/head table
frozen, as in embed mode `none`, these four tokens cannot be separated
enough by any hidden state, for any LoRA rank, LR, or step count. This is
the near-clone limitation the selective-rows module in
`train/selective_wte.py` was built for. It also explains why both LRs
plateau at the same loss and why the monolithic full fine-tune, which
trains the tied table, memorized the same answers.

Checks 1-3 exonerate the LoRA implementation itself: fresh adapters are
exact identities, gradients flow to B then A with the base bit-identical,
the trained adapter changes inference logits, and merged equals unmerged
within float32 reassociation. The peripheral items from Phase 0
(`apply_adapter` dropping saved dropout, unused `merge_lora`, unused
shape check) are not causal here: dropout is 0.0 in this config, the
trainer path was legacy with compile off, and checks ran in float32.

### Proposed minimal fix (not run; needs approval)

Rerun check 4 unchanged except `--embed-mode selective --row-select
theory-targets` (existing trainer/code path, no code change). That makes
the tied rows for the example's target tokens trainable; 30-ish rows for
one example. Same pass criterion: final-step train exact 1/1 and token
loss < 0.1 at lr 1e-3 (run lr 5e-5 only if 1e-3 fails, to keep it one
controlled change). If it passes, run check 5 (24 examples) with
selective rows on. If it still fails, the next suspect is trainer bf16
autocast, tested by one float32 1-example run. No sweep.

Stop point of the first Phase 1 pass: check 4 FAIL, check 5 skipped, no
code changes. Phase 2 was not started. The selective-embedding rerun
proposed above is not approved and was not run.

### Phase 1 amendments: check 3b pre-registration (written before the 3b runs)

New check 3b (in-memory vs saved-and-reloaded equivalence), added after
the first Phase 1 pass. Two training scenarios, both in-process replicas
of the trainer legacy path (same draw function `make_draw`, same legacy
collate and weighted loss, same AdamW groups, same `lr_at` schedule,
bf16 autocast, seed 0, no compile):

- 3b-A: check 4 setup. 1 theory example, rank 32, alpha 64, peak lr 1e-3,
  min lr 1e-4, warmup 20, 500 steps.
- 3b-B: D4-like setup. 24 theory examples, rank 32, alpha 64, peak lr
  1e-3, min lr 1e-4, warmup 20, 300 steps.

For each scenario, at the final step: compute train exact and train token
loss with the in-memory adapter (eval helpers from
`hive_h1_theory_diag.py`: `_eval_examples` for exact, `token_loss` for
loss, action_weight 1.0). Then save with `save_adapter` (trainer save
path, config mirroring the trainer `adapter_meta`). Then reload the saved
file twice, through the exact loaders the evals use:
`hive_h1_eval._load_adapter_model` and
`hive_hybrid_eval._load_adapter_model`, and recompute train exact and
token loss on each reloaded model with the same helpers.

Pass criteria, fixed now:

- Loaded `adapter_config` rank and alpha equal the saved config values
  (32 and 64), and every `LoRALinear.scaling` equals the saved
  alpha/rank (2.0).
- Reloaded LoRA state dict matches the in-memory state dict per key:
  same shapes, max abs diff exactly 0.0.
- Train exact count identical (in-memory vs each reloaded loader), every
  per-example generated text identical, and train token loss abs diff
  <= 1e-4 (exact diffs reported either way).

D4 adapters through both loaders (load only, no generation): for
`runs/hive-h1-d4-theory24-s0/adapter.pt` and `adapter-last.pt` from the
main checkout, load through both eval loaders and report the rank, alpha,
scaling set, LoRA tensor count, and first-block shapes each loader ends
up with, versus the config saved in each file. The Phase 0 concern was
the `cfg.get("rank") or 8` fallback in `apply_adapter`; it only triggers
when the saved rank is missing or 0.

Driver order and stop rule: D4 loader check first, then 3b-A, then 3b-B.
On any mismatch (config/scaling values, state-dict weights, exact count,
generated text, or loss beyond tolerance) the driver stops after writing
the measured values; later scenarios do not run. A mismatch here would
be reported as the likely cause of the 0/24 results instead of the
frozen-head geometry finding.

Strict shape checks on adapter load (report only in this phase, no code
change, no other behavior change): for the D4 adapters and the
`hive-v3-expand` adapters in the main checkout
(`math-selective-s0/s1/s2`, `bio-selective-s0/s1/s2`, `math-lora-s0`,
`bio-lora-s0`, plus their `adapter-last.pt` files), compare each saved
state dict against the shapes implied by its own saved config and the
base dims (hidden 768, targets `qkv/proj/fc/out`, 12 blocks): expected
key set and per-key shape. Report what a strict shape check at load time
would catch on these existing files, and what the current
key-set-only check in `load_adapter_state` would miss. Implementation is
deferred to a separate commit, as instructed; nothing is implemented here.

Run table: a table of every Phase 1 run (original pass plus amendments)
with trainer path, compile flag, LR schedule, steps, and which checkpoint
(final step or best-val step) each reported number comes from is added
with the amendment results below.

### Phase 1 amendments: check 3b results

Check 3b PASS on every comparison (driver stopped on no mismatch; all
scenarios ran).

D4 adapters through both eval loaders (load-only check): both
`adapter.pt` (step 50) and `adapter-last.pt` (step 300) load through
`hive_h1_eval._load_adapter_model` and `hive_hybrid_eval._load_adapter_model`
with rank 32, alpha 64.0, scaling set {2.0}, 96 LoRA tensors,
4,718,592 params, identical block-0 shapes. This equals the saved config
in each file. The `cfg.get("rank") or 8` fallback in `apply_adapter` did
not trigger because both files save rank 32. The fallback concern is
therefore not the cause of the D4 0/24 results.

3b-A (1 example, 500 steps, lr 1e-3): in-memory final train exact 0/1,
token loss 1.139248, last trainer-replica train loss 1.1018 (matches the
check 4 trainer run at lr 1e-3). After `save_adapter` and reload through
each loader: exact 0/1, token loss 1.139248 (abs diff 0.0), generated
text identical, LoRA state dict max abs diff 0.0 on all 96 tensors,
loaded rank/alpha/scaling equal to saved (32 / 64.0 / {2.0}).

3b-B (24 examples, 300 steps, lr 1e-3): in-memory final train exact 0/24,
token loss 1.227852 (matches D4 step-300 adapter 1.2279 rounded), last
train loss 1.2304. After save and reload through each loader: exact 0/24,
token loss 1.227852 (abs diff 0.0), all 24 generated texts identical,
state dict max abs diff 0.0, rank/alpha/scaling equal to saved.

Conclusion of 3b: in-memory and reloaded adapters are identical through
both eval loader paths, for fresh adapters and for the D4 adapters. A
save/load mismatch is ruled out as the cause of 0/24. The frozen-head
near-clone geometry finding from check 4 stands.

Strict shape check report (report only, no code change in this phase):
18 existing adapter files were checked on CPU against the shapes implied
by their own saved configs (12 blocks, targets `qkv/proj/fc/out`, hidden
768): D4 `adapter.pt` and `adapter-last.pt`, plus hive-v3-expand
`math-selective-s0/s1/s2`, `bio-selective-s0/s1/s2`, `math-lora-s0`,
`bio-lora-s0`, each `adapter.pt` and `adapter-last.pt`. All 18 pass a
strict check (key set and every shape match their saved rank). Every
file is rank 32, alpha 64.0, 96 tensors, 4,718,592 params. Selective
files carry a wte payload whose row count matches its weight shape
(math 151 rows, bio 356 rows). So a strict shape check would catch
nothing on these valid files. Measured `copy_` semantics relevant to
the current key-set-only check in `load_adapter_state`: copying
(32, 768) into (8, 768) raises RuntimeError, while copying (1, 768)
into (8, 768) silently broadcasts. A strict check would therefore catch,
loudly and early: a missing-rank config silently falling back to rank 8
(all 96 shapes mismatch; today this surfaces only as a cryptic copy
error), any config-vs-tensor rank mismatch, and degenerate broadcastable
shape mismatches that today pass silently. Implementation remains
deferred to a separate commit, as approved. No behavior was changed in
that report-only pass. Implemented after Phase 2 in the separate
strict-shape commit on this branch: `load_adapter_state` now raises
`ValueError` naming the mismatched keys and shapes before copying, with
unit tests in `train/tests/test_adapter.py` covering a broadcastable
shape and a wrong-rank shape. Valid adapters load exactly as before.

### Phase 1 amendments: selective-rows rerun and CPU counts (pre-registered)

Selective check 4 rerun (approved after 3b). Identical to check 4 except
`--embed-mode selective --row-select theory-targets`. Trainer: legacy
path, `--no-compile`, seed 0, 1 theory example, rank 32, alpha 64,
500 steps, batch 8 x grad accum 2, theory_ratio 1.0, warmup 20. Two runs:
peak lr 1e-3 (min 1e-4) and peak lr 5e-5 (min 5e-6). Embedding rows use
the trainer embed defaults from `DEFAULTS` (lr 5e-5, min lr 5e-6), since
`modular-math.json` has no embed block. Trainable rows are exactly the
sorted unique masked-token ids of the single training sample under
theory-targets selection: 24 ids
[13, 78, 264, 299, 331, 352, 555, 647, 920, 1658, 2659, 2684, 3118, 3529,
8358, 8836, 9591, 12199, 12843, 16964, 21356, 32691, 50258, 50263],
including the four failing tokens ` div` (2659), ` prim` (2684), `ero`
(3529), `isible` (12843), plus the `answer` action row (50258) and END
row (50263). Rows actually trained are verified from each run's saved
config (`n_selected_rows`) and adapter wte payload after the runs.
Evaluation per run, reported separately: final checkpoint
(`adapter-last.pt`, step 500) and best-val checkpoint (`adapter.pt`,
best step from `summary.json`), each with train exact, train token loss,
val exact and val token loss at theory limit 1 via the eval-theory
helper, plus per-position CE at the four failing positions (y positions
18, 23, 30, 31 for ` prim`, `ero`, ` div`, `isible`) computed
teacher-forced on the training example. Pass criterion is the check 4
criterion on the final checkpoint: train exact 1/1 and token loss < 0.1.

CPU count 1 (TinyStories occurrences): the base-125m-v2 saved config has
dataset `roneneldan/TinyStories`, tokenizer gpt2, `train_stories: null`,
`val_stories: 2000`. Per `train/data.py`, `load("train", None)` builds
`train-full.bin` (all train stories tokenized GPT-2 uint16, EOT appended
per story), which `train/train.py` loads as the training array. Count
occurrences of token ids 2659, 3529, 2684, 12843 over the whole shard at
`E:\Proyectos\faku-org\cortex\train\data\train-full.bin` in the main
checkout (read only), and report the total uint16 token count read.

CPU count 2 (near-identical cluster): frozen tied table is
`wte.weight` (tied to `head.weight`) in
`runs/router-125m-v2-ext/ckpt/best.pt`, 50304 rows of dim 768. For each
row, cosine to its nearest other row; count rows with nearest-neighbour
cosine > 0.999. Gold-token membership uses ordinary tokens (id < 50256;
EOT and special rows excluded) with mask 1 in the Hive v3 domain train
pools from `hive_h1_data.load_domain_data` on the main data dirs
(fraction 1.0, seed 0, no theory limit): math pools are theory plus
arithmetic, biology pools are the bio train samples. Report per domain:
unique gold token ids, occurrences of gold tokens across pool samples
(counted with multiplicity per sample), how many unique ids and how many
occurrences fall in the > 0.999 cluster, and percentages. Also report
the math theory-pool subset separately.

### Phase 1 amendments: selective-rows check 4 results

Selective check 4 PASS on both LRs (primary criterion on the final
checkpoint). Setup as pre-registered: legacy trainer, compile off,
`--embed-mode selective --row-select theory-targets`, seed 0, 1 theory
example, 500 steps. Saved configs confirm per run: trainer
`{path: legacy, compile: false}`, embed
`{mode: selective, select: theory-targets, lr: 5e-05, min_lr: 5e-06}`,
`n_selected_rows` 24, `n_row_params` 18432, `n_trainable` 4737024
(4,718,592 LoRA + 18,432 embedding rows). The saved adapter wte payload
row ids equal the pre-registered 24-id list in all four checkpoints
(final and best, both LRs).

| Peak lr (min lr) | Checkpoint evaluated                                                         | Train exact | Train token loss | Val exact (24) | Val token loss |
| ---------------- | ---------------------------------------------------------------------------- | ----------- | ---------------- | -------------- | -------------- |
| 1e-3 (1e-4)      | Final, step 500 (`adapter-last.pt`)                                          | 1/1         | 0.000060         | 1/24           | 12.8078        |
| 1e-3 (1e-4)      | Best-val, step 50 (`adapter.pt`, summary best_step 50)                       | 1/1         | 0.922501         | 1/24           | 10.0570        |
| 5e-5 (5e-6)      | Final, step 500 (`adapter-last.pt`)                                          | 1/1         | 0.000137         | 0/24           | 8.8715         |
| 5e-5 (5e-6)      | Best-val, step 500 (`adapter.pt`, summary best_step 500; same step as final) | 1/1         | 0.000137         | 0/24           | 8.8715         |

Per-position CE at the four previously failing positions (teacher-forced,
bf16 eval path, y positions 18/23/30/31):

| Checkpoint                 | ` prim` (2684) CE / p(gold) | `ero` (3529) CE / p(gold) | ` div` (2659) CE / p(gold) | `isible` (12843) CE / p(gold) |
| -------------------------- | --------------------------- | ------------------------- | -------------------------- | ----------------------------- |
| lr 1e-3 final 500          | 0.0004 / 0.999577           | 0.0003 / 0.999746         | 0.0005 / 0.999542          | 0.0006 / 0.999403             |
| lr 1e-3 best 50            | 6.8689 / 0.001040           | 5.3613 / 0.004695         | 7.4032 / 0.000609          | 7.8843 / 0.000377             |
| lr 5e-5 final 500 (= best) | 0.0011 / 0.998905           | 0.0007 / 0.999285         | 0.0009 / 0.999111          | 0.0010 / 0.999044             |

All four positions rank gold 1st in every row above. Trainer loss went
from 11.1521 at step 1 to a printed 0.0001 at step 500 in both runs
(elapsed 63.58 s at lr 1e-3, 57.17 s at lr 5e-5). Val theory loss
degrades sharply, as expected when overfitting one example; the val
numbers are reported, not used for the pass criterion, which is the
pre-registered train criterion.

Interpretation: changing only the embedding mode (none to selective,
same seed, data, LR schedules, steps, trainer, and compile settings)
removes the plateau entirely. The frozen tied head was the binding
constraint on the original check 4. The original check 4 (embed `none`)
result stands as FAIL; this selective variant passes. The selective
24-example check 5 was not run: the approval for this round covered the
check 4 rerun and the CPU counts only.

### CPU counts: TinyStories occurrences and near-identical cluster

Count 1, TinyStories training stream for base-125m-v2. Provenance:
saved `runs/base-125m-v2/config.json` in the main checkout
(`dataset: roneneldan/TinyStories`, `tokenizer: gpt2`,
`train_stories: null`, `val_stories: 2000`); `train/train.py` loads
`data.load("train", d["train_stories"])`; `train/data.py` builds
`train-full.bin` for `n_stories=None` by tokenizing all train stories
(GPT-2, EOT appended per story, uint16). Counted over the whole shard
`E:\Proyectos\faku-org\cortex\train\data\train-full.bin` (read only):

- File size 947,984,472 bytes; total tokens read 473,992,236.
- ` div` (id 2659): 4 occurrences.
- ` prim` (id 2684): 5 occurrences.
- `ero` (id 3529): 25 occurrences.
- `isible` (id 12843): 0 occurrences.

Count 2, near-identical rows in the frozen tied table of
`runs/router-125m-v2-ext/ckpt/best.pt` (`wte.weight`, 50304 rows x 768,
float32; nearest-neighbour cosine excluding self, computed on CPU):

- Rows with nearest-neighbour cosine > 0.999: 35,086 of 50,304 (69.75%).
- Rows > 0.9999: 28,558 (56.77%). Rows > 0.99: 41,588 (82.67%).
- The four tokens: ` div` nearest cosine 0.999988, ` prim` 0.999957,
  `ero` 0.999701, `isible` 1.000000 (0.99999982 before rounding). All
  four are in the > 0.999 set.

Gold-token membership in that > 0.999 set. Definition: ordinary tokens
(id < 50256, EOT and special rows excluded) at mask-1 positions in the
Hive v3 domain train pools from `load_domain_data` on the main data
dirs (fraction 1.0, seed 0, no theory limit). Occurrences count every
masked occurrence across pool samples.

| Domain / pool   | Samples | Unique gold tokens | Occurrences | Unique in cluster | Occurrences in cluster |
| --------------- | ------- | ------------------ | ----------- | ----------------- | ---------------------- |
| Math theory     | 96      | 209                | 2,560       | 53 (25.36%)       | 396 (15.47%)           |
| Math arithmetic | 1,000   | 1,075              | 25,358      | 30 (2.79%)        | 30 (0.12%)             |
| Math all pools  | 1,096   | 1,272              | 27,918      | 83 (6.53%)        | 426 (1.53%)            |
| Biology         | 344     | 155                | 860         | 31 (20.00%)       | 132 (15.35%)           |

The cluster is a property of most of this checkpoint's tied table, not
only of the four failing tokens. Membership alone does not decide
whether a token can be learned with trainable rows (the Hive v3
selective adapters train exactly their domain target rows). With the
table frozen, 25.36% of unique math-theory gold tokens (15.47% of
occurrences) sit in the > 0.999 set, including all four tokens that
blocked the original check 4.

### All Phase 1 runs: trainer, compile, LR, steps, evaluated checkpoint

| Run                        | Trainer                                                                                 | Compile                                          | LR peak / min (embed LR if any)                                       | Steps                    | Checkpoint evaluated for reported numbers                                                      |
| -------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------- | ------------------------ | ---------------------------------------------------------------------------------------------- |
| Checks 1-3 (in-process)    | Legacy-equivalent custom loop (`collate_fixed` + `weighted_loss`, trainer AdamW groups) | Off (no `torch.compile`)                         | 1e-3 / 1e-4, warmup 20                                                | 5 used                   | Fresh adapter step 0; step 5 in-memory and merged (same weights)                               |
| D4 re-eval, best           | Legacy trainer as of D4 run time (pre-fast-trainer code)                                | Off (`train.compile=false` honored by that code) | 1e-3 / 1e-4, warmup 20                                                | 300 trained (Dec 30 run) | `adapter.pt`, step 50 (best-val)                                                               |
| D4 re-eval, last           | Same D4 run                                                                             | Off                                              | 1e-3 / 1e-4                                                           | 300 trained              | `adapter-last.pt`, step 300 (final)                                                            |
| Check 4, lr 1e-3           | Legacy (`--legacy-trainer`)                                                             | False (saved config)                             | 1e-3 / 1e-4, warmup 20                                                | 500                      | Final step 500 primary; best-val step 50 secondary                                             |
| Check 4, lr 5e-5           | Legacy                                                                                  | False                                            | 5e-5 / 5e-6, warmup 20                                                | 500                      | Final step 500 primary; best-val step 100 secondary                                            |
| Per-token CE diagnostic    | Eval only (bf16 autocast) on check 4 lr 1e-3 final                                      | n/a                                              | n/a                                                                   | 0                        | Check 4 lr 1e-3 `adapter-last.pt`, step 500                                                    |
| Check 3b, D4 loaders       | Eval loaders only (load + config/scaling/shapes)                                        | n/a                                              | n/a                                                                   | 0                        | D4 `adapter.pt` step 50 and `adapter-last.pt` step 300, through both loaders                   |
| Check 3b-A (1 example)     | Legacy-equivalent in-process replica of trainer legacy path                             | Off                                              | 1e-3 / 1e-4, warmup 20                                                | 500                      | Final step 500: in-memory, then saved and reloaded through both loaders                        |
| Check 3b-B (24 examples)   | Same replica                                                                            | Off                                              | 1e-3 / 1e-4, warmup 20                                                | 300                      | Final step 300: in-memory, then saved and reloaded through both loaders                        |
| Strict-shape inventory     | CPU load only                                                                           | n/a                                              | n/a                                                                   | 0                        | 18 existing adapter files (D4 x2, hive-v3-expand x16), `adapter.pt` and `adapter-last.pt` each |
| Selective check 4, lr 1e-3 | Legacy, embed selective theory-targets (24 rows)                                        | False                                            | LoRA 1e-3 / 1e-4; embed 5e-5 / 5e-6; warmup 20                        | 500                      | Final step 500 primary; best-val step 50 secondary                                             |
| Selective check 4, lr 5e-5 | Legacy, embed selective theory-targets (24 rows)                                        | False                                            | LoRA 5e-5 / 5e-6; embed 5e-5 / 5e-6; warmup 20                        | 500                      | Final step 500 primary; best-val step 500 (same checkpoint) secondary                          |
| CPU counts                 | No training (TinyStories shard count; cluster + gold membership on CPU)                 | n/a                                              | n/a (base-125m-v2 original training config only for shard provenance) | 0                        | `train-full.bin` full stream; `router-125m-v2-ext` tied table, all 50,304 rows                 |

### Selective check 5 pre-registration (written before the run)

Selective check 5, approved after the selective check 4 pass. Better LR
selection uses the original rule on the selective check 4 finals: lower
final train token loss wins, tie to lr 1e-3. Selective check 4 finals
were 0.000060 at lr 1e-3 and 0.000137 at lr 5e-5, so better LR is peak
lr 1e-3 (min lr 1e-4). Setup otherwise identical to D4 and to selective
check 4: legacy trainer, `--no-compile`, `--embed-mode selective
--row-select theory-targets`, seed 0, `theory_train_limit` 24,
theory_ratio 1.0, rank 32, alpha 64, 300 steps (D4 length), batch 8 x
grad accum 2, max_len 128, warmup 20. Embed lr and min lr are the
trainer defaults 5e-5 and 5e-6.

Trainable rows (theory-targets selection on the 24-example pool,
computed from the same loader the trainer uses, before the run): 73 ids
[13, 52, 64, 78, 84, 264, 267, 271, 274, 284, 285, 292, 299, 331, 352,
362, 384, 390, 395, 401, 429, 523, 551, 552, 555, 636, 647, 723, 805, 920,
1216, 1288, 1401, 1582, 1619, 1658, 1734, 2380, 2616, 2659, 2684, 2699,
2850, 3118, 3529, 3671, 4448, 4679, 4892, 5470, 6557, 7079, 8358, 8836,
9527, 9591, 12199, 12843, 14083, 16964, 18840, 18912, 21356, 23430,
31457, 32691, 33721, 40138, 44456, 45329, 46668, 50258, 50263],
including the four check 4 tokens (2659, 2684, 3529, 12843) and specials
50258/50263. The 24 train examples are the first 24 theory train rows
(six concepts: primo, compuesto, par, fraccion, numerador, denominador;
four phrasings each), the same slice D4 used. Row ids are verified after
the run from the saved config and adapter payload.

Evaluation (D4 format, each checkpoint separately): final
`adapter-last.pt` (step 300, primary) and best-val `adapter.pt`
(best step from summary, secondary), via eval-theory at limit 24:
train exact n/24, train token loss, val exact n/24, val token loss.
Pass criterion, fixed now: final checkpoint train exact 24/24 and train
token loss < 0.1. GPU minutes and peak VRAM are recorded from the
trainer summary (elapsed_s, peak_vram_gb) and driver timing.

### Selective check 5 results

Selective check 5 PASS on the primary criterion. Run
`lora-sanity-c5sel-lr1e-3-s0`: legacy trainer, compile off (saved
config), embed selective theory-targets with embed lr 5e-5/min 5e-6,
LoRA lr 1e-3/min 1e-4, 300 steps, seed 0. Saved config:
`n_selected_rows` 73, `n_row_params` 56064, `n_trainable` 4774656.
Adapter payload row ids equal the pre-registered 73-id list exactly.
Trainer summary: best_step 50, elapsed 37.32 s, peak VRAM 2.163 GB
(driver wall time for the training subprocess 43.62 s = 0.727 GPU
minutes; eval subprocesses timed separately in the run artifacts).

| Checkpoint evaluated                | Train exact (24) | Train token loss | Val exact (24) | Val token loss |
| ----------------------------------- | ---------------- | ---------------- | -------------- | -------------- |
| Final, step 300 (`adapter-last.pt`) | 24/24            | 0.032218         | 4/24           | 8.678801       |
| Best-val, step 50 (`adapter.pt`)    | 6/24             | 1.200334         | 1/24           | 7.421750       |

Final-step train exact is 24/24 with token loss 0.032218 (< 0.1), so the
pre-registered pass criterion holds. Val exact 4/24 at the final step
(1/24 at best-val) shows the 24-example fit does not generalize to the
val phrasings/concepts; that is reported as measured and is not part of
the pass criterion. All 24 final train generations use the `answer`
action. The best-val checkpoint (step 50, chosen by the trainer val
metric that averages theory with untrained arithmetic) does not pass
the train criterion; only the final checkpoint does. This mirrors D4,
where best-val selection also picked step 50.

## Phase 2 pre-registration: arithmetic copy constraint (written before Phase 2 runs)

Finding on support: the Hive hybrid eval path did not support
`--copy-constraint`. `ModuleBank` in `train/hive_hybrid_eval.py`
constructed its `runtime.Router` without the argument (runtime default
False), and neither `hive_hybrid_eval.py` nor
`train/hive_hybrid_eval_b.py` had the CLI flag.
`train/eval_router.py` already supports it (passes
`copy_constraint` to `runtime.load_router`). Wiring added without
changing the existing implementation in `runtime.py` or
`copyconstraint.py`: `ModuleBank` gains a `copy_constraint=False`
parameter passed to its `Router`, and both hybrid eval scripts gain a
`--copy-constraint` flag that passes it through (7 added lines total
across the two files). Grammar stays on in both paths, as in P2b and
in the v2 measurements.

Route-b arithmetic protocol: items are the `family == "arithmetic"`
rows of `data-gen/hive-hybrid-route-b/test.jsonl` (34 items; sha256
verified against `freeze.json` before the runs and recorded after).
Seeds 0, 1, 2 as in P2b: per seed one `ModuleBank` with that seed's
hive-v3-expand selective adapters (loaded as in P2b; arithmetic
generation itself uses the base Router), bank seed equal to the run
seed, `force_execute=True`, route `base` (the gold route for these
items and the P2b policy_arith generation path). `audit_trace=True`,
`audit_lens=False` (the runtime contract is that audit output must not
change greedy tokens; the off-mode reproduction criterion below checks
this empirically). Modes: copy off (default) and copy on, everything
else identical. Metrics aggregated over the 102 seed-items:
exact match (bank verifier ok: executed final equals gold value),
`execute_wrong` (`hive_hybrid_analyze.classify_failure` returns
`execute_wrong` on the trace record), invalid scripts (trace
`execute.valid is False`).

Pass/fail criteria, fixed now:

- Reproduction: copy-off exact must be 0/102, matching P2b (all 102
  arithmetic items `execute_wrong` in every arm including oracle). If
  off-mode differs, that is reported as a reproduction failure with the
  measured difference and the protocol/code differences identified
  (forced-execute generation is the P2b policy_arith path; lens off is
  the one deliberate difference from the P2b trace settings).
- Copy helps (route-b): copy-on exact > copy-off exact.
- Operand traces: paired off/on items where the generated script
  differs. Report the first 3 such items in (seed, file order) where the
  on-mode script operands match the gold script operands while the
  off-mode operands differ; if execution produces no such item, report
  the first 3 operand-differing pairs regardless of exactness, and say
  so. Each trace shows prompt, gold script/value, off script and
  result, on script and result.

v2 arithmetic protocol: `train/eval_router.py` in router mode on the
arithmetic subset of the main checkout
`data-gen/out-v2/test.jsonl` (rows with `family == "aritmetica"`,
written to a temporary subset file; the frozen source file is read
only and its sha256 is recorded). Checkpoint
`runs/router-125m-v2-ext/ckpt/best.pt` (the Hive base used by P2b
generation; note the Dec 27 / Dec 29 v2 measurements of 50.7% to 84.0%
used `router-125m-v2`, so the off-mode level here need not equal 50.7%
and any level difference is explained by checkpoint, not hidden by
selection). Grammar on (default), no search-check, default temperature
and result-calibration handling of `load_router` (values recorded from
the output JSON), single deterministic pass per mode (eval_router has
no seed argument). Modes: without and with the existing
`--copy-constraint`. Metrics over the subset: exact (output
`overall.accuracy` and count), `execute_wrong` defined for this path as
rows with target `execute`, predicted `execute`, and verifier not ok,
invalid scripts (`overall.invalid_scripts`). Copy helps (v2) requires
copy-on exact > copy-off exact. No subset or item selection beyond the
family filter, fixed now.

Timing: per-mode wall time from the driver and peak GPU memory sampled
with `nvidia-smi` every 2 s during each mode are recorded as GPU
minutes and peak VRAM. Frozen sets are verified by sha256 before and
after (route-b freeze file; v2 source file hash recorded, file never
written).

## Phase 2 results: arithmetic copy constraint

Wiring (before these runs): `ModuleBank` gained `copy_constraint=False`
passed to its `runtime.Router`, and both hybrid eval scripts gained
`--copy-constraint`. `runtime.py`, `copyconstraint.py`, and the grammar
are unchanged. The v2 path already had the flag in `eval_router.py`.

A first Phase 2 attempt was discarded as invalid: this fresh worktree
had no `node_modules`, so the QuickJS sandbox CLI failed every script
execution (v2 exec_errors 150/150 in both modes, exact 0/150 both).
After `bun install` in the worktree and a direct sandbox check
(`BigInt("12") + BigInt("39")` returning `"51"`), the full Phase 2
protocol was rerun. All numbers below are from the rerun. Script texts
from the discarded attempt paired identically (60 differing pairs), but
its exact counts are not reported as results.

Hash checks: route-b test file LF-normalized sha256 equals the freeze
value before and after (`26835598a4e57b0862d6d4ff83631fc3f9a5d4e051e2d116089d9e7048481cb5`;
the raw bytes in this CRLF checkout hash differently, which is a
checkout line-ending artifact, not a content change). v2 source
`test.jsonl` LF-normalized sha256
`2a98b41a7d1ddcfc77b9b6028821e4aeb75aaf44d06a2d73f248a118b42ec671`
before and after. Frozen files were never written.

Route-b arithmetic (34 items x seeds 0, 1, 2 = 102, forced execute,
base Router, grammar on, audit trace on, lens off):

| Mode     | Exact         | execute_wrong | Invalid scripts | Wall time | GPU minutes | Peak GPU mem sampled |
| -------- | ------------- | ------------- | --------------- | --------- | ----------- | -------------------- |
| Copy off | 0/102 (0.00%) | 102           | 0               | 67.24 s   | 1.121       | 5,072 MB             |
| Copy on  | 0/102 (0.00%) | 102           | 0               | 76.67 s   | 1.278       | 5,116 MB             |

Peak GPU memory is total `nvidia-smi` memory used sampled every 2 s
during the mode (includes desktop baseline), not process-private
allocation. Reproduction: copy-off exact 0/102 with 102 execute_wrong
matches P2b exactly (all 102 arithmetic items wrong in every arm
including oracle; our generation path is the P2b policy_arith forced
execute path, with lens off as the one deliberate trace difference).
Copy-on verdict on route-b: FAIL against the pre-registered criterion.
Exact does not improve (0/102 both modes).

Operand traces (first 3 differing pairs, seed 0; the same scripts
repeat at seeds 1 and 2, 20 unique items x 3 seeds = 60 differing
pairs, and in all 60 the copy-on second operand is the empty string):

- Prompt `Calcula 12 mas 39 y devolve el total.` Gold script
  `return String(BigInt("12") + BigInt("39"));` (51). Off:
  `return String(BigInt("12") + BigInt("27"));` result `"39"`. On:
  `return String(BigInt("12") + BigInt(""));` result `"12"`.
- Prompt `Calcula 23 mas 58 y devolve el total.` Gold
  `return String(BigInt("23") + BigInt("58"));` (81). Off second operand
  `27` (result `"50"`). On second operand empty (result `"23"`).
- Prompt `Calcula 54 mas 86 y devolve el total.` Gold
  `return String(BigInt("54") + BigInt("86"));` (140). Off second
  operand `27` (result `"81"`). On second operand empty (result `"54"`).

Paired stats over the 60 differing pairs: copy-on operands match gold
operands in 0 pairs; off second operand is `27` in 15 pairs; copy-on
second operand is empty in 60/60; first operand matches gold in 18/60
copy-on pairs and 12/60 copy-off pairs. The other 42 seed-items
(14 unique items) generate identical scripts in both modes and are
wrong in both. Mechanism, as measured: the copy constraint removes
non-prompt operand tokens (`27` and digit strings not in the prompt),
but on these new route-b phrasings the model's preferred allowed
continuation inside the string literal is the empty string, not the
gold operand token. Constraining to prompt literals does not force
selecting the right prompt literal.

v2 arithmetic (`eval_router.py`, router-125m-v2-ext, temperature
2.376302480697632 and its `result_calibration.json` in both modes,
grammar on, no search-check; subset is the 150 `aritmetica` rows of
600):

| Mode     | Exact            | execute_wrong (defined in pre-registration) | Invalid scripts | Exec errors | Wall time | GPU minutes | Peak GPU mem sampled |
| -------- | ---------------- | ------------------------------------------- | --------------- | ----------- | --------- | ----------- | -------------------- |
| Copy off | 78/150 (52.00%)  | 72                                          | 2               | 8           | 96.71 s   | 1.612       | 4,543 MB             |
| Copy on  | 127/150 (84.67%) | 23                                          | 0               | 3           | 104.40 s  | 1.740       | 4,521 MB             |

Action accuracy is 100% in both modes (every item predicted execute).
Copy-on verdict on v2: PASS against the criterion (+49 items,
+32.67 points, invalid scripts 2 to 0). Level differences vs the
historical Dec 27/Dec 29 v2 measurements (50.7% off, 84.0% with
copy+check on `router-125m-v2`): this run uses `router-125m-v2-ext`
(off 52.00% vs 50.7%) and copy only without search-check (84.67% vs
84.0%); search-check does not affect execute items, and checkpoint is
the remaining difference. One fixed-operand v2 example: prompt
`Restá 32 a 113.` (gold `return String(BigInt("113") - BigInt("32"));`),
off script first operand `750` (wrong), on script
`return String(BigInt("113") - BigInt("32"));` exact, final `81`.

Phase 2 pinning summary:

| Run                       | Path                                                                 | Compile                                              | LR / steps             | Checkpoint evaluated                                                                                        |
| ------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------- |
| Route-b arithmetic off/on | `ModuleBank` forced execute per seed 0/1/2, audit trace on, lens off | n/a (eval generation, eager bf16 autocast in Router) | n/a / 0 training steps | Base `router-125m-v2-ext` generation; per-seed selective adapters loaded as in P2b (unused by execute path) |
| v2 arithmetic off/on      | `eval_router.py` router mode, grammar on                             | n/a (same generation stack)                          | n/a / 0                | `router-125m-v2-ext/ckpt/best.pt`, temp 2.376302480697632                                                   |

Overall Phase 2 verdict: MIXED, failing the pre-registered both-sets
criterion. The existing copy constraint helps the trained v2 arithmetic
phrasings strongly (78 to 127 of 150, invalid scripts to zero) and does
not help route-b arithmetic at all (0/102 in both modes, empty-operand
failure mode on the new phrasings). For route-b style arithmetic the
next step remains the P2b recommendation: parse detected arithmetic
deterministically into the sandbox call, rather than relying on
constrained generation alone. No routing, gate, generator, or frozen
set was changed by Phase 2; the only code change is the flag wiring
above.

### Phase 2b results: empty-operand guard, executor invalid rule, rerun, parser baseline

Changes made (this round, after the pre-registration above):

- Copy guard (`train/copyconstraint.py`): `ScriptCopy.allowed` detects a
  numeric-operand context (direct argument of `BigInt`, `Number`,
  `parseInt`, or `parseFloat`, by the generated bytes ending in that
  call's opening quote) and `_str_allowed` then refuses closing-quote
  tokens while the literal is empty. Non-numeric empty literals stay
  closable. Regression tests in `train/tests/test_copy_constraint.py`
  pass, including: `BigInt("` with empty content blocks `"` and `");`
  while gold operand tokens stay allowed; `String("` and a name
  comparison `=== "` empty literals still close.
- Executor (`data-gen/exec-cli.ts` `validateScript`, shared by validate
  and run modes): a direct empty string literal argument to `BigInt`,
  `Number`, `parseInt`, or `parseFloat` (double-quoted, single-quoted,
  or empty template literal, spaces allowed) is now an invalid script
  (`literal numérico vacío en <fn>`), never executed as 0. Tests in
  `data-gen/exec-cli.test.ts` (6 invalid, 4 valid cases) pass. Invalid
  script definition change vs earlier runs: previously invalid meant
  parse/identifier validation failure and empty numeric literals
  executed (`BigInt("")` = 0n, `Number("")` = 0, `parseInt("")` = NaN).
  From this change, empty numeric literals are invalid scripts and are
  counted in invalid counts, and a Router run that generates one
  abstains with `invalid_script` instead of executing a 0 operand.
  Invalid counts below are therefore not directly comparable to Phase 2
  without this note.

Model rerun (same protocols as Phase 2, guard and executor change in
place; route-b freeze sha and v2 source sha verified unchanged):

| Set / mode        | Exact            | execute_wrong | Invalid scripts | Exec errors            | Wall     | GPU minutes | Peak GPU mem sampled |
| ----------------- | ---------------- | ------------- | --------------- | ---------------------- | -------- | ----------- | -------------------- |
| Route-b off (102) | 0/102            | 102           | 87              | n/a (trace valid flag) | 73.62 s  | 1.227       | 7,084 MB             |
| Route-b on (102)  | 39/102 (38.24%)  | 63            | 0               | n/a                    | 108.01 s | 1.800       | 7,119 MB             |
| v2 off (150)      | 78/150 (52.00%)  | 72            | 3               | 8                      | 147.04 s | 2.451       | 6,608 MB             |
| v2 on (150)       | 129/150 (86.00%) | 21            | 0               | 4                      | 150.51 s | 2.508       | 6,846 MB             |

Route-b counts: the test file has 34 unique arithmetic items; seeds
0, 1, 2 give 102 seed-items. The "20 unique items" from the diagnosis
was only the subset whose scripts changed under copy in Phase 2
(20 x 3 = 60), not the item total. Generation is deterministic per
item: in both modes every item produces the identical script at all
three seeds (measured), so per-item results below are exact counts
over the three seeds with identical scripts. Copy-off exact stays
0/102 as in P2b and Phase 2; its invalid count rises 0 to 87 because
29 unique off-mode items generate an empty numeric literal in the
first script (previously executed as 0, now invalid). Copy-on exact
rises 0/102 to 39/102 with the guard: empty second operands are
eliminated (0 remaining), and on 13 unique items the model then emits
the gold operands. v2 copy-off exact is unchanged at 78/150 with
invalid 2 to 3 under the new definition; copy-on rises 127 to 129/150
with invalid 0 in both Phase 2 and Phase 2b.

Route-b per unique item (gold operands from the prompt pair; off and
on operands are the generated first-script operands, identical across
seeds; parser column is the non-model baseline exact count per item):

| Item           | Gold operands | Off operands | On operands                     | Off exact/3 | On exact/3 | Parser exact |
| -------------- | ------------- | ------------ | ------------------------------- | ----------- | ---------- | ------------ |
| arithmetic-000 | 12, 39        | 12, 27       | 12, 39                          | 0/3         | 3/3        | 1/1          |
| arithmetic-001 | 18, 47        | 18, empty    | 18, 47                          | 0/3         | 3/3        | 1/1          |
| arithmetic-002 | 23, 58        | 23, 27       | 23, 58                          | 0/3         | 3/3        | 1/1          |
| arithmetic-003 | 31, 64        | 31, empty    | 31, 64 (operator `*`, gold `+`) | 0/3         | 0/3        | 1/1          |
| arithmetic-004 | 36, 29        | 36, empty    | 36, 36                          | 0/3         | 0/3        | 1/1          |
| arithmetic-005 | 42, 77        | 42, empty    | 42, 77                          | 0/3         | 3/3        | 1/1          |
| arithmetic-006 | 49, 18        | 18, empty    | 18, 18                          | 0/3         | 0/3        | 1/1          |
| arithmetic-007 | 54, 86        | 54, 27       | 54, 86                          | 0/3         | 3/3        | 1/1          |
| arithmetic-008 | 61, 33        | 61, empty    | 61, 61                          | 0/3         | 0/3        | 1/1          |
| arithmetic-009 | 67, 45        | 67, 27       | 67, 67                          | 0/3         | 0/3        | 1/1          |
| arithmetic-010 | 73, 28        | 57, empty    | 73, 73                          | 0/3         | 0/3        | 1/1          |
| arithmetic-011 | 79, 52        | 33, empty    | 79, 79                          | 0/3         | 0/3        | 1/1          |
| arithmetic-012 | 84, 16        | 16, empty    | 16, 84                          | 0/3         | 3/3        | 1/1          |
| arithmetic-013 | 91, 37        | 91, empty    | 91, 91                          | 0/3         | 0/3        | 1/1          |
| arithmetic-014 | 97, 44        | 97, empty    | 97, 97                          | 0/3         | 0/3        | 1/1          |
| arithmetic-015 | 103, 68       | other, empty | 103, 68                         | 0/3         | 3/3        | 1/1          |
| arithmetic-016 | 109, 25       | 33, empty    | 25, 25                          | 0/3         | 0/3        | 1/1          |
| arithmetic-017 | 116, 57       | 57, empty    | 57, 57                          | 0/3         | 0/3        | 1/1          |
| arithmetic-018 | 122, 81       | 33, empty    | 122, 81                         | 0/3         | 3/3        | 1/1          |
| arithmetic-019 | 128, 34       | 64, 27       | 128, 128                        | 0/3         | 0/3        | 1/1          |
| arithmetic-020 | 135, 49       | 57, empty    | 49, 135                         | 0/3         | 3/3        | 1/1          |
| arithmetic-021 | 141, 72       | 33, empty    | 72, 141                         | 0/3         | 0/3        | 1/1          |
| arithmetic-022 | 147, 26       | 33, empty    | 26, 147                         | 0/3         | 3/3        | 1/1          |
| arithmetic-023 | 154, 63       | empty, empty | 63, 63                          | 0/3         | 0/3        | 1/1          |
| arithmetic-024 | 160, 88       | other, empty | 88, 88                          | 0/3         | 0/3        | 1/1          |
| arithmetic-025 | 166, 41       | 33, empty    | 41, 41                          | 0/3         | 0/3        | 1/1          |
| arithmetic-026 | 173, 55       | empty, empty | 173, 173                        | 0/3         | 0/3        | 1/1          |
| arithmetic-027 | 179, 22       | other, empty | 22, 22                          | 0/3         | 0/3        | 1/1          |
| arithmetic-028 | 186, 74       | 74, empty    | 74, 74                          | 0/3         | 0/3        | 1/1          |
| arithmetic-029 | 192, 39       | 57, empty    | 39, 192                         | 0/3         | 3/3        | 1/1          |
| arithmetic-030 | 198, 67       | 33, empty    | 198, 198                        | 0/3         | 0/3        | 1/1          |
| arithmetic-031 | 205, 48       | other, empty | 48, 48                          | 0/3         | 0/3        | 1/1          |
| arithmetic-032 | 211, 83       | other, empty | 211, 83                         | 0/3         | 3/3        | 1/1          |
| arithmetic-033 | 217, 36       | 217, empty   | 217, 36                         | 0/3         | 3/3        | 1/1          |

Deterministic parser baseline (non-model, no GPU; prompt text only,
executed through the same sandbox, CPU wall time from bun subprocesses):

| Set                            | Exact   | Parse failures | CPU wall time |
| ------------------------------ | ------- | -------------- | ------------- |
| Route-b arithmetic (34 unique) | 34/34   | 0              | 4.43 s        |
| v2 arithmetic (150)            | 150/150 | 0              | 21.29 s       |

Parser rules: powmod templates build the gold loop script; `Restá B a
A.` reverses operand order for subtraction; otherwise the two prompt
integers in order with the operator from symbol or keyword (`+`, `más`,
`mas`, `Sumá`, `-`, `menos`, `×`, `por`, `Multiplicá`). It is reported
side by side as a non-model baseline and is not a model result: on
these closed arithmetic templates it is exact by construction, which
is precisely the P2b recommendation for detected arithmetic. The
model with copy filter on remains the model result (route-b 39/102,
v2 129/150); the parser shows the ceiling a deterministic path would
reach on the same items (route-b 102/102 seed-expanded, v2 150/150).

### CPU diagnosis: why the second operand is empty on route-b (no GPU)

Method (CPU only, frozen files untouched): the `ScriptCopy` candidate
logic from `train/copyconstraint.py` was run directly on prompts. Its
number set for a prompt is every digit run in the prompt bytes plus the
constants 0 to 10 (`ScriptCopy.nums`). A gold operand is copyable only
if it is in that set and aligned-closed in the prompt
(`_in_p(operand, closed=True)`). The allowed-token set at the second
operand was measured by feeding the gold script prefix up to
`BigInt("` for the second operand into `ScriptCopy.allowed`.

Five route-b prompts (first five changed items, all the same template)
next to the first five v2 arithmetic rows in file order. Token ids are
GPT-2 ids of the exact prompt text. In every row below, both gold
operands are in the number set and aligned-closed.

Route-b, template `Calcula A mas B y devolve el total.`:

| Item           | Prompt                                  | Token ids                                                            | Number set (prompt runs + 0..10) | Gold operands allowed at 2nd operand                                                       |
| -------------- | --------------------------------------- | -------------------------------------------------------------------- | -------------------------------- | ------------------------------------------------------------------------------------------ |
| arithmetic-000 | `Calcula 12 mas 39 y devolve el total.` | [9771, 3129, 64, 1105, 12422, 5014, 331, 1614, 6442, 1288, 2472, 13] | {12, 39, 0..10}                  | 63 tokens allowed incl. `39` (id 2670) and closing-quote tokens (`"` id 1, `");` id 15341) |
| arithmetic-002 | `Calcula 23 mas 58 y devolve el total.` | [9771, 3129, 64, 2242, 12422, 7618, 331, 1614, 6442, 1288, 2472, 13] | {23, 58, 0..10}                  | 63 tokens incl. `58` (id 3365) and closing quotes                                          |
| arithmetic-007 | `Calcula 54 mas 86 y devolve el total.` | [9771, 3129, 64, 7175, 12422, 9849, 331, 1614, 6442, 1288, 2472, 13] | {54, 86, 0..10}                  | 63 tokens incl. `86` (id 4521) and closing quotes                                          |
| arithmetic-009 | `Calcula 67 mas 45 y devolve el total.` | [9771, 3129, 64, 8275, 12422, 4153, 331, 1614, 6442, 1288, 2472, 13] | {67, 45, 0..10}                  | 63 tokens incl. `45` (id 2231) and closing quotes                                          |
| arithmetic-010 | `Calcula 73 mas 28 y devolve el total.` | [9771, 3129, 64, 8854, 12422, 2579, 331, 1614, 6442, 1288, 2472, 13] | {73, 28, 0..10}                  | 63 tokens incl. `28` (id 2078) and closing quotes                                          |

v2 (first five `aritmetica` rows in `out-v2/test.jsonl` file order):

| Item                 | Prompt                                          | Token ids                                                                                                                     | Number set                                      | Gold at 2nd operand |
| -------------------- | ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | ------------------- |
| aritmetica-test-0103 | `Sumá 171701676442194329 y 749119364311398733.` | [13065, 6557, 1596, 1558, 486, 3134, 2414, 3682, 1129, 3559, 1959, 331, 767, 2920, 16315, 26780, 36244, 2670, 5774, 2091, 13] | {171701676442194329, 749119364311398733, 0..10} | 53 tokens allowed   |
| aritmetica-test-0086 | `¿Qué da 852 más 538?`                          | [126, 123, 4507, 2634, 12379, 807, 4309, 285, 40138, 642, 2548, 30]                                                           | {852, 538, 0..10}                               | 56 tokens allowed   |
| aritmetica-test-0058 | `Calculá 282 + 470.`                            | [9771, 3129, 6557, 41810, 1343, 38634, 13]                                                                                    | {282, 470, 0..10}                               | 58 tokens allowed   |
| aritmetica-test-0022 | `Sumá 714 y 386.`                               | [13065, 6557, 767, 1415, 331, 48340, 13]                                                                                      | {714, 386, 0..10}                               | 54 tokens allowed   |
| aritmetica-test-0068 | `Restá 87 a 106.`                               | [19452, 6557, 10083, 257, 15696, 13]                                                                                          | {87, 106, 0..10}                                | 54 tokens allowed   |

Cause classification for the 60 changed seed-items (20 unique items,
each generated identically at seeds 0, 1, 2, all with the route-b
template above). Categories were assigned from the measured extractor
output and the paired off/on scripts:

| Cause                                                                                        | Seed-items | Unique items |
| -------------------------------------------------------------------------------------------- | ---------- | ------------ |
| Extractor misses a gold operand (not in number set or not aligned)                           | 0          | 0            |
| Gold operands are candidates; copy-on first operand correct, second empty                    | 18         | 6            |
| Gold operands are candidates; copy-on both operands empty                                    | 30         | 10           |
| Gold operands are candidates; copy-on first operand is the other prompt number, second empty | 12         | 4            |

Raw examples beyond the three in the Phase 2 section:

- arithmetic-011 `Calcula 79 mas 52 y devolve el total.` Off:
  `return String(BigInt("33") + BigInt(""));` On:
  `return String(BigInt("") + BigInt(""));`
- arithmetic-022 `Calcula 147 mas 26 y devolve el total.` Off:
  `return String(BigInt("33") + BigInt(""));` On:
  `return String(BigInt("26") + BigInt(""));` (first operand copied
  from the second prompt number, second operand empty)

Mechanism: the extractor is not missing the operands. For every changed
item both gold operands are in `ScriptCopy.nums`, aligned-closed, and
the gold token id is in the allowed set at the second-operand position
(63 allowed tokens for the addition template, including the gold
operand and closing-quote tokens). The failure is a generation choice
inside the allowed set plus a literal loophole: `ScriptCopy._in_p`
returns True for the empty string, and `_str_allowed` therefore adds
closing-quote tokens (for example `"` id 1 and `");` id 15341) even
when no literal content has been generated yet. On these unseen
phrasings the gold operand token has very low probability (P2b
measured operand probabilities 0.004 to 0.05), its unconstrained
preference (`27`, or an already-empty second operand in some off-mode
scripts) is masked out or absent, and the argmax among the remaining
allowed tokens is a closing-quote token. The script stays valid and
executes with `BigInt("")` = 0, giving the gold first operand or zero
as the result. On v2 phrasings (in the router training distribution)
the gold operand token wins inside the same allowed set, which is why
copy raises v2 exact to 127/150.

Minimal fix proposal (not applied in this run): in
`ScriptCopy._str_allowed`, do not add closing-quote tokens while the
current literal is empty (require at least one copied token before a
literal opened during generation can close). One guard condition in
`train/copyconstraint.py`, plus a regression test in
`train/tests/test_copy_constraint.py` asserting that at a
`BigInt("` prefix the closing-quote tokens are not allowed while the
gold operand token is. Caveat: this also forbids intentionally empty
string literals in generated scripts; the arithmetic dataset never
needs one, but a general fix should scope the guard to literals whose
content must be copied. The deterministic-parser route from P2b
remains the more robust option for detected arithmetic.

### Check 5 follow-up: val gold tokens vs unlocked rows and cluster

Val gold tokens are the ordinary tokens (id < 50256) of the 24 val
theory answers (one per concept, as evaluated by eval-theory at
limit 24). The 73 unlocked rows are the selective check 5 payload ids.
Cluster membership reuses the measured nearest-neighbour cosines from
the CPU counts section above (no recomputation needed; that section
already reports the TinyStories frequencies, the 35,086-row cluster,
and per-domain gold membership).

| Val gold tokens (24 answers)         | Unique      | Occurrences  |
| ------------------------------------ | ----------- | ------------ |
| All val gold tokens                  | 209         | 640          |
| Among the 73 unlocked rows           | 71 (33.97%) | 362 (56.56%) |
| Inside the > 0.999 cluster           | 53 (25.36%) | 99 (15.47%)  |
| Unlocked and in cluster              | 12 (5.74%)  | 38 (5.94%)   |
| Locked (not unlocked) and in cluster | 41 (19.62%) | 61 (9.53%)   |

Relation to val exact 4/24 at the final selective checkpoint: the four
exact items (primo, compuesto, numerador, denominador) have every gold
token among the 73 unlocked rows (28/28, 27/27, 21/21, 21/21 tokens)
and zero locked-cluster tokens. The other two trained concepts
(par 16/16 tokens unlocked, fraccion 34/34 unlocked) still fail val,
so unlocking is necessary but not sufficient for phrasing
generalization. All 18 untrained-concept val items contain locked
tokens (8 to 20 per item); 17 of the 18 also contain locked-cluster
tokens (1 to 9 per item), and none of them is exact. In short: no val
item with a locked-cluster gold token is exact, and every exact item
has all gold tokens unlocked. The 4/24 val result is consistent with
both barriers together: only 6 of 24 concepts were trained with their
rows unlocked, and among untrained concepts the frozen near-duplicate
rows add a second, geometry-level barrier on top of the missing
knowledge.

### Phase 2b pre-registration: empty-operand guard, executor invalid rule, rerun, parser baseline

Approved changes, expectations fixed before implementing or rerunning:

1. Copy guard (`train/copyconstraint.py`, `ScriptCopy`): closing-quote
   tokens are not allowed while the current literal is empty when the
   literal is a numeric-operand argument (direct argument of `BigInt`,
   `Number`, `parseInt`, or `parseFloat`). Intentionally empty
   non-numeric literals (for example `String("")` or a name comparison
   `l.name === ""`) stay allowed. Regression tests in
   `train/tests/test_copy_constraint.py`: at a `BigInt("` prefix with
   empty content, closing-quote tokens are blocked and the gold operand
   token stays allowed; at a non-numeric `=== "` prefix, empty closing
   stays allowed.
2. Executor (`data-gen/exec-cli.ts` `validateScript`, used by both
   validate and run modes): a direct empty string literal argument to
   `BigInt`, `Number`, `parseInt`, or `parseFloat` is an invalid script
   (`empty numeric literal`), instead of executing as 0 (`BigInt("")`,
   `Number("")`), NaN (`parseInt("")`), or 0n. Unit tests in
   `data-gen/exec-cli.test.ts`. Definition change to note against
   earlier runs: invalid scripts previously counted only
   parse/identifier validation failures, and empty numeric literals
   executed. From this change on, empty numeric literals count as
   invalid scripts and never reach the sandbox, so invalid counts in
   the rerun are not directly comparable to the Phase 2 counts without
   this note (route-b invalid was 0 in both Phase 2 modes; v2 invalid
   was 2 off and 0 on).
3. Model rerun, same protocols as Phase 2 (route-b forced execute,
   seeds 0/1/2, audit trace on, lens off; v2 `eval_router.py` subset,
   same checkpoint and temperature), modes filter off vs on with the
   guard and executor change in place. Counts from the data itself:
   route-b has 34 unique arithmetic items, evaluated at 3 seeds for 102
   seed-items. The "20 unique items" in the diagnosis was only the
   subset whose scripts changed under copy in Phase 2 (20 x 3 = 60),
   not the item total. Route-b results are reported per unique item
   (result across the 3 seeds) and aggregated. Expectations: route-b
   copy-on empty second operands go to 0 by construction; exact may
   rise above 0/102 if the next allowed token is the gold operand, or
   stay 0 with wrong prompt operands if it is not. Route-b copy-off
   invalid scripts rise from 0 by the number of off-mode first scripts
   containing an empty numeric literal (unknown before the rerun;
   Phase 2 off scripts already contained empty second operands on some
   items). v2 copy-on exact stays near 127/150 (the guard only removes
   the empty-close option the model rarely chose there); v2 invalid
   counts may rise in off mode for the same reason.
4. Deterministic parser baseline (non-model, labeled as such): extract
   operands and operator from the prompt text and build the gold-style
   script, executed through the same sandbox executor. Route-b prompts
   are one template (`Calcula A mas B y devolve el total.`, 34 items).
   V2 prompts use 16 templates (binary `+`, `-`, `*` including the
   reversed `Restá B a A.` order, plus two powmod templates
   `Calculá A^E mod M.` and `¿Cuál es el resto de dividir A^E por M?`,
   which build the same `let r = 1n; for (...)` loop script as gold).
   Parser exact is reported over the same 34 route-b items (per unique
   item, no seeds) and 150 v2 items, with parse failures counted
   separately. Expectation: parser exact equals its parse-success count
   on covered templates (expected all 34 route-b and all 150 v2 if the
   template list above is complete, measured by the census).

GPU minutes and peak VRAM are recorded for the model rerun phases
(driver wall time and `nvidia-smi` sampling, as in Phase 2). The parser
variant runs on CPU through the bun sandbox only. Frozen sets are
hash-checked before and after as in Phase 2.
