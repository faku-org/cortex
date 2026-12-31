"""Oracle-plan dependency probe for Hive compose.

Measures hold_all vs incremental_sequential vs incremental_concurrent answers
when the correct two-part plan is provided. Biology parts use the expanded rank
32 biology adapter; arithmetic parts use the frozen base model with forced
execute action and the existing sandbox. Greedy decoding and KV cache are reused
from the runtime.

Timing seed 0 is run for all arms with repeats. Accuracy-only seeds (1, 2) run
incremental_sequential once because the model outputs do not depend on the
release policy.

Concurrency for incremental_concurrent on independent questions:
  - both ready parts start at the same question timestamp;
  - decoding is interleaved token by token on the single GPU (one token for
    biology, one token for arithmetic per round) using each model's KV cache;
  - when the arithmetic script finishes, its sandbox execution runs in a
    background thread while biology decoding continues if still active;
  - each part is released when its generation and (for arithmetic) sandbox
    execution finish.
Dependent questions only have one ready part at a time, so concurrent is
sequential for them. This is stated again in the results doc.
"""

import argparse
import json
import math
import re
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import torch

from actions import ACTION_TOKENS, END_ID, SPECIAL_IDS, load_model
from hive_h1_eval import _autocast, _load_adapter_model
from runtime import Router, VERIFY_CLI, exec_script, run_bun
from sft_format import decode, encode

ROOT = Path(__file__).resolve().parent.parent
MODULES = ("biology", "arithmetic")
ANSWER_ID = SPECIAL_IDS[ACTION_TOKENS["answer"]]
EXECUTE_ID = SPECIAL_IDS[ACTION_TOKENS["execute"]]
ABSTAIN_RAW = ACTION_TOKENS["abstain"]
BUDGETS = {"answer": 96, "execute": 320}


class PlanError(ValueError):
    """Invalid gold plan (cycle, unknown dependency, unknown module, ...)."""


def validate_plan(parts) -> list[dict]:
    """Validate a gold plan deterministically and return dependency order.

    Rejects unknown modules, duplicate/empty ids, unknown dependencies, self
    dependencies and cycles. The stable topological order preserves input order
    whenever several parts are ready.
    """
    if not isinstance(parts, list) or not parts:
        raise PlanError("plan must be a non-empty list")
    ids: list[str] = []
    by_id: dict[str, dict] = {}
    for part in parts:
        if not isinstance(part, dict):
            raise PlanError("each part must be an object")
        pid = part.get("id")
        if not isinstance(pid, str) or not pid:
            raise PlanError("part id must be a non-empty string")
        if pid in by_id:
            raise PlanError(f"duplicate part id: {pid}")
        module = part.get("module")
        if module not in MODULES:
            raise PlanError(f"unknown module for {pid}: {module!r}")
        prompt = part.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise PlanError(f"prompt must be a non-empty string for {pid}")
        if not isinstance(part.get("gold_answer"), str):
            raise PlanError(f"gold_answer must be a string for {pid}")
        deps = part.get("depends_on")
        if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            raise PlanError(f"depends_on must be a list of strings for {pid}")
        by_id[pid] = part
        ids.append(pid)
    for part in parts:
        pid = part["id"]
        for dep in part["depends_on"]:
            if dep == pid:
                raise PlanError(f"cycle: {pid} depends on itself")
            if dep not in by_id:
                raise PlanError(f"unknown dependency {dep} for {pid}")
    # Stable Kahn traversal in original order.
    order: list[str] = []
    done: set[str] = set()
    remaining = list(ids)
    while remaining:
        progressed = False
        for pid in list(remaining):
            if all(d in done for d in by_id[pid]["depends_on"]):
                order.append(pid)
                done.add(pid)
                remaining.remove(pid)
                progressed = True
        if not progressed:
            raise PlanError(f"cycle in plan: {remaining}")
    return [by_id[pid] for pid in order]


class GenerationState:
    """Step-wise greedy decoder with KV cache reused from runtime logic."""

    def __init__(self, router, model, prompt, action, max_new, start_abs):
        self.router = router
        self.model = model
        self.prompt = prompt
        self.action = action
        self.max_new = int(max_new)
        self.start_abs = float(start_abs)
        bs = int(model.block_size)
        ids = encode(prompt)[-(bs - self.max_new - 1) :]
        self.ids = ids + [SPECIAL_IDS[ACTION_TOKENS[action]]]
        self.out: list[int] = []
        self.n_new = 0
        self.prefilled = False
        self.done = False
        self.finish_abs = None
        self.window: list[int] = []
        self.clen = 0
        self.lg = None
        self.past = None

    def prefill(self):
        if self.prefilled:
            return
        bs = int(self.model.block_size)
        self.window = list(self.ids)[-bs:]
        self.lg, self.past = self.router._cached_step(
            self.window, None, model=self.model
        )
        self.clen = len(self.window)
        self.prefilled = True

    def step(self):
        if self.done:
            return
        if not self.prefilled:
            self.prefill()
        if self.n_new >= self.max_new:
            self.done = True
            return
        t = self.router._pick(self.lg, None, self.out)
        if t == END_ID:
            self.done = True
            return
        self.out.append(t)
        self.n_new += 1
        self.window.append(t)
        bs = int(self.model.block_size)
        if self.clen >= bs:
            self.window = self.window[-bs:]
            self.lg, self.past = self.router._cached_step(
                self.window, None, model=self.model
            )
            self.clen = len(self.window)
        else:
            self.lg, self.past = self.router._cached_step(
                [t], self.past, model=self.model
            )
            self.clen += 1
        if self.n_new >= self.max_new:
            self.done = True

    def text(self) -> str:
        return decode(self.out)


def _num_token(text: str) -> str | None:
    s = (text or "").strip()
    if s.endswith("."):
        s = s[:-1].strip()
    if re.fullmatch(r"-?\d+", s):
        return s
    return None


class ComposeRuntime:
    def __init__(self, base_path: Path, adapter_path: Path, device: str):
        self.device = device
        self.base = _load_adapter_model(str(base_path), str(adapter_path), device)
        self.bio_router = Router(
            self.base,
            temperature=1.0,
            graph=[],
            device=device,
            autocast=_autocast(device),
            grammar=False,
            kv_cache=True,
        )
        self.arith = load_model(str(base_path), device, extend=True)[0]
        self.arith.eval()
        self.arith_router = Router(
            self.arith,
            temperature=1.0,
            graph=[],
            device=device,
            autocast=_autocast(device),
            grammar=False,
            kv_cache=True,
        )

    def bio_state(self, prompt: str, start_abs: float) -> GenerationState:
        return GenerationState(
            self.bio_router,
            self.base,
            prompt,
            "answer",
            BUDGETS["answer"],
            start_abs,
        )

    def arith_state(self, prompt: str, start_abs: float) -> GenerationState:
        return GenerationState(
            self.arith_router,
            self.arith,
            prompt,
            "execute",
            BUDGETS["execute"],
            start_abs,
        )

    @staticmethod
    def run_sandbox(script: str) -> dict:
        if not script.strip():
            return {"ok": False, "error": "empty script", "result": None}
        try:
            return exec_script(script, None, mode="run")
        except Exception as e:  # subprocess/runtime failure becomes a failed part
            return {"ok": False, "error": str(e), "result": None}


def _biology_record(part, state: GenerationState, start_abs, finish_abs):
    text = state.text()
    return {
        "id": part["id"],
        "module": "biology",
        "prompt_used": part["prompt"],
        "dep_inputs": {},
        "action": "answer",
        "raw_output": ACTION_TOKENS["answer"] + text,
        "output_value": text,
        "tokens_generated": len(state.out),
        "abstained": False,
        "failed": False,
        "error": None,
        "start_abs": start_abs,
        "finish_abs": finish_abs,
        "release_abs": finish_abs,
    }


def _arithmetic_record(
    part, script, exec_res, start_abs, finish_abs, prompt_used, dep_inputs
):
    ok = bool(exec_res.get("ok"))
    result = exec_res.get("result")
    value = None
    if ok and result is not None:
        value = result if isinstance(result, str) else json.dumps(result)
    return {
        "id": part["id"],
        "module": "arithmetic",
        "prompt_used": prompt_used,
        "dep_inputs": dep_inputs,
        "action": "execute",
        "raw_output": ACTION_TOKENS["execute"] + script,
        "output_value": value,
        "script": script,
        "tokens_generated": None,
        "abstained": False,
        "failed": not ok or value is None,
        "error": None if ok else exec_res.get("error"),
        "start_abs": start_abs,
        "finish_abs": finish_abs,
        "release_abs": finish_abs,
    }


def _abstain_record(part, prompt_template, dep_inputs, reason, t_abs):
    return {
        "id": part["id"],
        "module": part["module"],
        "prompt_used": prompt_template,
        "dep_inputs": dep_inputs,
        "action": "abstain",
        "raw_output": ABSTAIN_RAW,
        "output_value": None,
        "script": None,
        "tokens_generated": 0,
        "abstained": True,
        "failed": True,
        "error": reason,
        "start_abs": t_abs,
        "finish_abs": t_abs,
        "release_abs": t_abs,
    }


def _prepare_dependent_prompt(part, records):
    deps = part["depends_on"]
    dep_inputs = {}
    if not deps:
        return part["prompt"], dep_inputs, None
    t_ready = 0.0
    for dep_id in deps:
        rec = records.get(dep_id)
        if rec is None:
            return part["prompt"], dep_inputs, "missing dependency"
        t_ready = max(t_ready, float(rec["finish_abs"]))
        if rec["abstained"] or rec["failed"] or rec["output_value"] is None:
            return (
                part["prompt"],
                dep_inputs,
                f"dependency {dep_id} failed or abstained",
            )
        dep_inputs[dep_id] = rec["output_value"]
    prompt = part["prompt"]
    if "{dep}" in prompt:
        if len(deps) != 1:
            return prompt, dep_inputs, "multiple dependencies with {dep} placeholder"
        dep_val = _num_token(str(dep_inputs[deps[0]]))
        if dep_val is None:
            return (
                prompt,
                dep_inputs,
                (
                    f"dependency {deps[0]} output is not a numeric token: "
                    f"{dep_inputs[deps[0]]!r}"
                ),
            )
        prompt = prompt.replace("{dep}", dep_val)
    return prompt, dep_inputs, None


def _run_bio_sync(runtime, part, prompt_used, dep_inputs, t_start):
    st = runtime.bio_state(prompt_used, t_start)
    st.prefill()
    while not st.done:
        st.step()
    t_end = time.perf_counter()
    rec = _biology_record(part, st, t_start, t_end)
    rec["prompt_used"] = prompt_used
    rec["dep_inputs"] = dep_inputs
    return rec


def _run_arith_sync(runtime, part, prompt_used, dep_inputs, t_start):
    st = runtime.arith_state(prompt_used, t_start)
    st.prefill()
    while not st.done:
        st.step()
    t_gen = time.perf_counter()
    script = st.text()
    exec_res = runtime.run_sandbox(script)
    t_end = time.perf_counter()
    rec = _arithmetic_record(
        part, script, exec_res, t_start, t_end, prompt_used, dep_inputs
    )
    rec["gen_finish_abs"] = t_gen
    rec["tokens_generated"] = len(st.out)
    return rec


def _part_after_dependency(part, records, t_now):
    prompt_used, dep_inputs, err = _prepare_dependent_prompt(part, records)
    if err is not None:
        deps = [
            float(records[d]["finish_abs"]) for d in part["depends_on"] if d in records
        ]
        t_ready = max(deps) if deps else t_now
        return _abstain_record(part, prompt_used, dep_inputs, err, t_ready), None
    return None, (prompt_used, dep_inputs)


def _run_part_sync(runtime, part, records, t_start=None):
    t_start = time.perf_counter() if t_start is None else t_start
    abstain, prep = _part_after_dependency(part, records, t_start)
    if abstain is not None:
        return abstain
    prompt_used, dep_inputs = prep
    if part["module"] == "biology":
        return _run_bio_sync(runtime, part, prompt_used, dep_inputs, t_start)
    return _run_arith_sync(runtime, part, prompt_used, dep_inputs, t_start)


def _run_independent_concurrent(runtime, parts, t0):
    """Interleave two ready independent parts and overlap sandbox with decoding."""
    records = {}
    if len(parts) != 2:
        # Fallback for unusual plans: schedule ready parts sequentially.
        for p in parts:
            records[p["id"]] = _run_part_sync(runtime, p, records)
        return records
    # Map modules to states; plan has one biology and one arithmetic, but keep
    # this generic for two ready parts.
    states = {}
    for p in parts:
        if p["module"] == "biology":
            states[p["id"]] = runtime.bio_state(p["prompt"], t0)
        else:
            states[p["id"]] = runtime.arith_state(p["prompt"], t0)
    pending_gen = list(parts)
    bio_records = {}
    gen_done: dict[str, float] = {}
    arith_thread = None
    arith_future = None
    arith_part = None
    arith_exec = None
    arith_exec_finish = None
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        # Interleave: each round advances one token for each unfinished decoder.
        while pending_gen or arith_future is not None:
            progressed = False
            for p in list(pending_gen):
                st = states[p["id"]]
                if not st.prefilled:
                    st.prefill()
                    progressed = True
                elif not st.done:
                    st.step()
                    progressed = True
                if st.done:
                    t_done = time.perf_counter()
                    gen_done[p["id"]] = t_done
                    pending_gen.remove(p)
                    if p["module"] == "biology":
                        bio_records[p["id"]] = _biology_record(p, st, t0, t_done)
                    else:
                        script = st.text()
                        arith_part = p
                        arith_exec_finish = None

                        def job(code=script):
                            res = runtime.run_sandbox(code)
                            return res, time.perf_counter()

                        arith_future = executor.submit(job)
            if arith_future is not None and arith_future.done():
                res, t_done = arith_future.result()
                arith_exec = res
                arith_exec_finish = t_done
                st = states[arith_part["id"]]
                script = st.text()
                rec = _arithmetic_record(
                    arith_part,
                    script,
                    arith_exec,
                    t0,
                    arith_exec_finish,
                    arith_part["prompt"],
                    {},
                )
                rec["gen_finish_abs"] = gen_done[arith_part["id"]]
                rec["tokens_generated"] = len(st.out)
                records[arith_part["id"]] = rec
                arith_future = None
                arith_part = None
            if not progressed and arith_future is not None:
                # Only the sandbox is left (both decoders finished).
                res, t_done = arith_future.result()
                st = states[arith_part["id"]]
                script = st.text()
                rec = _arithmetic_record(
                    arith_part,
                    script,
                    res,
                    t0,
                    t_done,
                    arith_part["prompt"],
                    {},
                )
                rec["gen_finish_abs"] = gen_done[arith_part["id"]]
                rec["tokens_generated"] = len(st.out)
                records[arith_part["id"]] = rec
                arith_future = None
                arith_part = None
    finally:
        executor.shutdown(wait=True)
    for pid, rec in bio_records.items():
        records[pid] = rec
    # Ensure every part has a record.
    for p in parts:
        records.setdefault(
            p["id"], _abstain_record(p, p["prompt"], {}, "missing result", t0)
        )
    return records


def run_question(runtime, question, mode: str) -> dict:
    parts = validate_plan(question["gold_plan"])
    t0 = time.perf_counter()
    records: dict[str, dict] = {}
    release_hold = mode == "hold_all"
    if mode == "incremental_concurrent":
        ready = [p for p in parts if all(d in records for d in p["depends_on"])]
        if len(ready) >= 2 and all(not p["depends_on"] for p in ready):
            records.update(_run_independent_concurrent(runtime, ready, t0))
        else:
            # Dependent plans have one ready part at a time; run them one by one.
            for p in parts:
                deps_done = all(d in records for d in p["depends_on"])
                if not deps_done:
                    rec = _abstain_record(p, p["prompt"], {}, "dependency not run", t0)
                else:
                    rec = _run_part_sync(runtime, p, records)
                records[p["id"]] = rec
    else:
        for p in parts:
            if not all(d in records for d in p["depends_on"]):
                rec = _abstain_record(p, p["prompt"], {}, "dependency not run", t0)
            else:
                rec = _run_part_sync(runtime, p, records)
            records[p["id"]] = rec
    t_end = time.perf_counter()
    ordered = []
    for p in parts:
        rec = records[p["id"]]
        if release_hold:
            rec["release_abs"] = t_end
        ordered.append(rec)
    total_abs = t_end if release_hold else max(r["finish_abs"] for r in ordered)
    return {
        "mode": mode,
        "t0": t0,
        "total_abs": total_abs,
        "parts": ordered,
        "release_hold": release_hold,
    }


def _rel(t_abs, t0):
    return round(max(0.0, t_abs - t0), 6)


def _verify(examples_outputs) -> list[dict]:
    if not examples_outputs:
        return []
    payload = [{"example": ex, "output": out} for ex, out in examples_outputs]
    out = []
    for start in range(0, len(payload), 200):
        out.extend(run_bun(VERIFY_CLI, payload[start : start + 200], timeout=600))
    return out


def _verifier_example(question_part, prompt=""):
    module = question_part["module"]
    if module == "biology":
        return {
            "id": question_part["id"],
            "family": "biologia",
            "subtype": "biologia",
            "split": "test",
            "prompt": prompt or question_part["prompt"],
            "target_action": "answer",
            "target_text": question_part["gold_answer"],
            "verify": {
                "kind": "answer_exact",
                "expected": question_part["gold_answer"],
            },
            "entities": [],
        }
    return {
        "id": question_part["id"],
        "family": "aritmetica",
        "subtype": "compose",
        "split": "test",
        "prompt": prompt or question_part["prompt"],
        "target_action": "execute",
        "target_text": "",
        "verify": {
            "kind": "script_result",
            "expected": {"value": question_part["gold_answer"], "world": None},
        },
        "entities": [],
    }


def _run_task_batch(runtime, questions, mode: str) -> dict:
    out = {}
    for q in questions:
        raw = run_question(runtime, q, mode)
        item = {}
        t0 = raw["t0"]
        for rec in raw["parts"]:
            item[rec["id"]] = {
                "module": rec["module"],
                "prompt_used": rec["prompt_used"],
                "dep_inputs": rec["dep_inputs"],
                "action": rec["action"],
                "output_value": rec["output_value"],
                "raw_output": rec["raw_output"],
                "script": rec.get("script"),
                "tokens_generated": rec.get("tokens_generated"),
                "abstained": rec["abstained"],
                "failed": rec["failed"],
                "error": rec["error"],
                "start_s": _rel(rec["start_abs"], t0),
                "finish_s": _rel(rec["finish_abs"], t0),
                "release_s": _rel(rec["release_abs"], t0),
                "gen_finish_s": _rel(rec.get("gen_finish_abs", rec["finish_abs"]), t0),
            }
        parts = list(item.values())
        total_s = round(_rel(raw["total_abs"], t0), 6)
        first_release_s = round(min(p["release_s"] for p in parts), 6)
        # Dependency timing checks use relative times on the same t0 base.
        released_early = 0
        started_early = 0
        for part in q["gold_plan"]:
            for dep in part["depends_on"]:
                dep_finish = item[dep]["finish_s"]
                if item[part["id"]]["release_s"] < dep_finish - 1e-6:
                    released_early += 1
                if item[part["id"]]["start_s"] < dep_finish - 1e-6:
                    started_early += 1
        out[q["id"]] = {
            "mode": mode,
            "total_s": total_s,
            "first_released_s": first_release_s,
            "parts": item,
            "release_before_dependency": released_early,
            "started_before_dependency": started_early,
        }
    return out


def _iter_run_records(all_runs):
    for arm_runs in all_runs.values():
        for repeat_runs in arm_runs.values():
            for qid, run in repeat_runs.items():
                yield qid, run


def _attach_verification(all_runs, questions_by_id):
    """Verify every unique (part, raw output) once with verify.ts."""
    cache = {}
    todo = []
    prompt_by_key = {}
    for qid, run in _iter_run_records(all_runs):
        for pid, rec in run["parts"].items():
            key = (qid, pid, rec["raw_output"])
            if key in prompt_by_key:
                continue
            prompt_by_key[key] = rec["prompt_used"]
            todo.append(key)
            cache[key] = None
    payload = []
    keys = []
    for qid, pid, raw in todo:
        q = questions_by_id[qid]
        part = {p["id"]: p for p in q["gold_plan"]}[pid]
        prompt = prompt_by_key.get((qid, pid, raw), "")
        payload.append((_verifier_example(part, prompt), raw))
        keys.append((qid, pid, raw))
    results = _verify(payload)
    for key, result in zip(keys, results):
        cache[key] = result
    for qid, run in _iter_run_records(all_runs):
        for pid, rec in run["parts"].items():
            key = (qid, pid, rec["raw_output"])
            result = cache[key]
            rec["verified_ok"] = bool(result["ok"])
            rec["verified_reason"] = result["reason"]
    return cache


def _quantile(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    if q == 0.5:
        return s[len(s) // 2]
    if q == 0.95:
        return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def _ms_stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0, "p50_ms": None, "p95_ms": None}
    return {
        "n": len(vals),
        "p50_ms": round(_quantile(vals, 0.5) * 1000.0, 3),
        "p95_ms": round(_quantile(vals, 0.95) * 1000.0, 3),
        "mean_ms": round(sum(vals) / len(vals) * 1000.0, 3),
    }


def _question_timing(run, question_part_ids):
    parts = run["parts"]
    first_release = min(parts[pid]["release_s"] for pid in question_part_ids)
    total = run["total_s"]
    correct_releases = [
        parts[pid]["release_s"]
        for pid in question_part_ids
        if parts[pid].get("verified_ok")
    ]
    first_correct = min(correct_releases) if correct_releases else None
    return total, first_release, first_correct


def summarize_arm(
    questions,
    runs_by_repeat: dict[str, dict],
    repeat_ids: list[str],
    arm: str,
):
    """Compute accuracy and timing metrics for one arm and seed."""
    kinds = {"independent": [], "dependent": [], "all": []}
    for q in questions:
        for key in (q["kind"], "all"):
            kinds[key].append(q)
    per_repeat = {}
    # Accuracy is deterministic; compute per repeat and check consistency.
    acc_per_repeat = {}
    for rid in repeat_ids:
        runs = runs_by_repeat[rid]
        metrics = {}
        for kind, qs in kinds.items():
            n = len(qs)
            p1_ok = p2_ok = both_ok = no_correct = 0
            p2_given_p1_ok = [0, 0]
            p2_given_p1_wrong = [0, 0]
            p2_given_p1_abstain = [0, 0]
            release_early = 0
            start_early = 0
            for q in qs:
                run = runs[q["id"]]
                pids = [p["id"] for p in q["gold_plan"]]
                r1 = run["parts"][pids[0]].get("verified_ok", False)
                r2 = run["parts"][pids[1]].get("verified_ok", False)
                p1_ok += int(r1)
                p2_ok += int(r2)
                both_ok += int(r1 and r2)
                if not r1 and not r2:
                    no_correct += 1
                if kind == "dependent":
                    if r1:
                        p2_given_p1_ok[0] += int(r2)
                        p2_given_p1_ok[1] += 1
                    else:
                        p2_given_p1_wrong[0] += int(r2)
                        p2_given_p1_wrong[1] += 1
                        if run["parts"][pids[0]].get("abstained"):
                            p2_given_p1_abstain[0] += int(r2)
                            p2_given_p1_abstain[1] += 1
                release_early += run["release_before_dependency"]
                start_early += run["started_before_dependency"]
            rate = lambda a, b: (a / b) if b else None
            metrics[kind] = {
                "n": n,
                "parts": {
                    "part1_correct": p1_ok,
                    "part2_correct": p2_ok,
                    "both_correct": both_ok,
                    "no_correct": no_correct,
                    "part1_accuracy": rate(p1_ok, n),
                    "part2_accuracy": rate(p2_ok, n),
                    "both_accuracy": rate(both_ok, n),
                    "no_correct_share": rate(no_correct, n),
                },
                "release_before_dependency": release_early,
                "started_before_dependency": start_early,
            }
            if kind == "dependent":
                metrics[kind]["part2_given_part1_correct"] = {
                    "n": p2_given_p1_ok[1],
                    "correct": p2_given_p1_ok[0],
                    "accuracy": rate(p2_given_p1_ok[0], p2_given_p1_ok[1]),
                }
                metrics[kind]["part2_given_part1_wrong"] = {
                    "n": p2_given_p1_wrong[1],
                    "correct": p2_given_p1_wrong[0],
                    "accuracy": rate(p2_given_p1_wrong[0], p2_given_p1_wrong[1]),
                }
                metrics[kind]["part2_given_part1_abstain"] = {
                    "n": p2_given_p1_abstain[1],
                    "correct": p2_given_p1_abstain[0],
                    "accuracy": rate(p2_given_p1_abstain[0], p2_given_p1_abstain[1]),
                }
        acc_per_repeat[rid] = metrics
    # Primary accuracy uses the first repeat; record whether later repeats match.
    primary_acc = acc_per_repeat[repeat_ids[0]]
    acc_consistent = all(acc_per_repeat[rid] == primary_acc for rid in repeat_ids)

    # Per repeat timing percentiles; primary aggregates per-question median over repeats.
    timing_by_repeat = {}
    for rid in repeat_ids:
        runs = runs_by_repeat[rid]
        tm = {}
        for kind, qs in kinds.items():
            first_rel, first_corr, total = [], [], []
            no_correct = 0
            for q in qs:
                pids = [p["id"] for p in q["gold_plan"]]
                t_total, t_first, t_corr = _question_timing(runs[q["id"]], pids)
                total.append(t_total)
                first_rel.append(t_first)
                if t_corr is None:
                    no_correct += 1
                else:
                    first_corr.append(t_corr)
            tm[kind] = {
                "first_released": _ms_stats(first_rel),
                "first_correct": _ms_stats(first_corr),
                "total": _ms_stats(total),
                "no_correct_share": no_correct / len(qs) if qs else None,
                "n_with_correct": len(first_corr),
            }
        timing_by_repeat[rid] = tm

    primary_timing = {}
    for kind, qs in kinds.items():
        first_rel, first_corr, total = [], [], []
        no_correct = 0
        for q in qs:
            pids = [p["id"] for p in q["gold_plan"]]
            per_first = []
            per_corr = []
            per_total = []
            for rid in repeat_ids:
                run = runs_by_repeat[rid][q["id"]]
                t_total, t_first, t_corr = _question_timing(run, pids)
                per_total.append(t_total)
                per_first.append(t_first)
                if t_corr is not None:
                    per_corr.append(t_corr)
            total.append(statistics.median(per_total))
            first_rel.append(statistics.median(per_first))
            if per_corr:
                first_corr.append(statistics.median(per_corr))
            else:
                no_correct += 1
        primary_timing[kind] = {
            "first_released": _ms_stats(first_rel),
            "first_correct": _ms_stats(first_corr),
            "total": _ms_stats(total),
            "no_correct_share": no_correct / len(qs) if qs else None,
            "n_with_correct": len(first_corr),
            "aggregation": "per-question median over repeats, then p50/p95 across questions",
        }
    return {
        "accuracy": primary_acc,
        "accuracy_consistent_across_repeats": acc_consistent,
        "timing": primary_timing,
        "timing_by_repeat": timing_by_repeat,
        "release_before_dependency": sum(
            acc_per_repeat[rid][k]["release_before_dependency"]
            for rid in repeat_ids
            for k in ("independent", "dependent", "all")
        )
        // 2,
        "started_before_dependency": sum(
            acc_per_repeat[rid][k]["started_before_dependency"]
            for rid in repeat_ids
            for k in ("independent", "dependent", "all")
        )
        // 2,
    }


def _write_question_files(
    out_dir: Path,
    seed: int,
    questions,
    all_runs,
    arm_names,
    repeat_ids,
    verify_marks=True,
):
    seed_dir = out_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    qs_by_id = {q["id"]: q for q in questions}
    for q in questions:
        payload = {
            "question": q,
            "seed": seed,
            "runs": {},
        }
        for arm in arm_names:
            arm_runs = {}
            for rid in repeat_ids:
                if arm in all_runs and rid in all_runs[arm]:
                    run = all_runs[arm][rid][q["id"]]
                    parts = {}
                    for pid, rec in run["parts"].items():
                        parts[pid] = {
                            "module": rec["module"],
                            "prompt_used": rec["prompt_used"],
                            "dep_inputs": rec["dep_inputs"],
                            "action": rec["action"],
                            "raw_output": rec["raw_output"],
                            "output_value": rec["output_value"],
                            "abstained": rec["abstained"],
                            "failed": rec["failed"],
                            "error": rec["error"],
                            "verified_ok": rec.get("verified_ok"),
                            "verified_reason": rec.get("verified_reason"),
                            "start_s": rec["start_s"],
                            "gen_finish_s": rec["gen_finish_s"],
                            "finish_s": rec["finish_s"],
                            "release_s": rec["release_s"],
                            "tokens_generated": rec.get("tokens_generated"),
                        }
                    arm_runs[rid] = {
                        "total_s": run["total_s"],
                        "first_released_s": run["first_released_s"],
                        "first_correct_s": min(
                            [
                                parts[p["id"]]["release_s"]
                                for p in q["gold_plan"]
                                if parts[p["id"]].get("verified_ok")
                            ],
                            default=None,
                        ),
                        "release_before_dependency": run["release_before_dependency"],
                        "started_before_dependency": run["started_before_dependency"],
                        "parts": parts,
                    }
            if arm_runs:
                payload["runs"][arm] = arm_runs
        (seed_dir / f"{q['id']}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def _outputs_equal_across_arms(all_runs, questions, arms, repeat_ids):
    for q in questions:
        pids = [p["id"] for p in q["gold_plan"]]
        ref = None
        for arm in arms:
            for rid in repeat_ids:
                if arm not in all_runs or rid not in all_runs[arm]:
                    continue
                run = all_runs[arm][rid][q["id"]]
                cur = tuple((pid, run["parts"][pid]["raw_output"]) for pid in pids)
                if ref is None:
                    ref = cur
                elif cur != ref:
                    return False
    return True


def run_seed(
    seed: int,
    questions: list[dict],
    runtime: ComposeRuntime,
    out_dir: Path,
    arms: list[str],
    repeats: int,
    mode: str = "timing",
):
    qs_by_id = {q["id"]: q for q in questions}
    all_runs: dict[str, dict[str, dict]] = {arm: {} for arm in arms}
    if mode == "timing":
        repeat_ids = [str(i + 1) for i in range(repeats)]
        # Warmup outside timing on first two independent and two dependent
        # questions for each arm.
        warm_qs = [q for q in questions if q["kind"] == "independent"][:2] + [
            q for q in questions if q["kind"] == "dependent"
        ][:2]
        for arm in arms:
            for q in warm_qs:
                run_question(runtime, q, arm)
        order_cycle = arms
        for idx, rid in enumerate(repeat_ids):
            rotated = (
                order_cycle[idx % len(order_cycle) :]
                + order_cycle[: idx % len(order_cycle)]
            )
            for arm in rotated:
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                runs = _run_task_batch(runtime, questions, arm)
                if torch.cuda.is_available():
                    peak = torch.cuda.max_memory_allocated() / 1e9
                else:
                    peak = 0.0
                for qid, run in runs.items():
                    run["peak_vram_gb"] = peak
                all_runs[arm][rid] = runs
        _attach_verification(all_runs, qs_by_id)
        _write_question_files(out_dir, seed, questions, all_runs, arms, repeat_ids)
        arms_summary = {}
        for arm in arms:
            arms_summary[arm] = summarize_arm(questions, all_runs[arm], repeat_ids, arm)
            peaks = [
                all_runs[arm][rid][q["id"]]["peak_vram_gb"]
                for rid in repeat_ids
                for q in questions
            ]
            arms_summary[arm]["peak_vram_gb"] = round(max(peaks), 3)
        return {
            "seed": seed,
            "mode": "timing",
            "repeats": repeats,
            "arms": arms_summary,
            "outputs_identical_across_arms": _outputs_equal_across_arms(
                all_runs, questions, arms, repeat_ids
            ),
            "runs": all_runs,
        }
    # accuracy-only mode: one arm, one run
    arm = arms[0]
    runs = _run_task_batch(runtime, questions, arm)
    all_runs[arm]["1"] = runs
    _attach_verification(all_runs, qs_by_id)
    _write_question_files(out_dir, seed, questions, all_runs, [arm], ["1"])
    summary = summarize_arm(questions, all_runs[arm], ["1"], arm)
    return {
        "seed": seed,
        "mode": "accuracy",
        "repeats": 1,
        "arms": {arm: summary},
        "runs": all_runs,
    }


def _strip_runs(seed_result):
    return {k: v for k, v in seed_result.items() if k != "runs"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="docs/hive-compose-results/dataset.json")
    ap.add_argument("--base", default="runs/router-125m-v2-ext/ckpt/best.pt")
    ap.add_argument(
        "--adapter-pattern",
        default="runs/hive-h1-data2-modular-s{seed}-bio/adapter.pt",
    )
    ap.add_argument("--out-dir", default="docs/hive-compose-results")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["hold_all", "incremental_sequential", "incremental_concurrent"],
    )
    ap.add_argument("--timing-seed", type=int, default=0)
    ap.add_argument("--accuracy-seeds", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--skip-accuracy-seeds", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = dataset["questions"]
    if args.limit:
        # Keep a small sample with both kinds and stable order.
        half = max(1, args.limit // 2)
        ind = [q for q in questions if q["kind"] == "independent"][:half]
        dep = [q for q in questions if q["kind"] == "dependent"][:half]
        questions = ind + dep
        questions = questions[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_path = ROOT / args.base
    summary_path = out_dir / "summary.json"
    previous = {}
    if summary_path.exists():
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
    summary = {
        "generated_at": datetime.now().isoformat(),
        "dataset": str(dataset_path),
        "dataset_seed": dataset.get("seed"),
        "dataset_counts": dataset.get("counts"),
        "config": {
            "base": args.base,
            "adapter_pattern": args.adapter_pattern,
            "device": args.device,
            "arms": args.arms,
            "timing_seed": args.timing_seed,
            "timing_repeats": args.repeats,
            "accuracy_seeds": args.accuracy_seeds,
            "greedy": True,
            "biology_module": "expanded rank 32 biology adapter, forced answer action, KV cache",
            "arithmetic_module": "frozen base model, forced execute action, no grammar, sandbox result",
            "concurrency": (
                "incremental_concurrent interleaves one biology token and one "
                "arithmetic token per round on the single GPU and runs arithmetic "
                "sandbox execution in a background thread while biology decoding "
                "continues if active; dependent questions have one ready part at a "
                "time so they are sequential"
            ),
        },
        "timing_seeds": previous.get("timing_seeds", {}) if args.skip_timing else {},
        "accuracy_seeds": previous.get("accuracy_seeds", {})
        if args.skip_accuracy_seeds
        else {},
    }
    seeds_to_run = []
    if not args.skip_timing:
        seeds_to_run.append(args.timing_seed)
    if not args.skip_accuracy_seeds:
        seeds_to_run.extend(s for s in args.accuracy_seeds if s != args.timing_seed)
    runtimes = {}
    for seed in seeds_to_run:
        adapter = ROOT / args.adapter_pattern.format(seed=seed)
        if not adapter.exists():
            raise SystemExit(f"missing adapter: {adapter}")
        if seed not in runtimes:
            runtimes[seed] = ComposeRuntime(base_path, adapter, args.device)
        rt = runtimes[seed]
        if seed == args.timing_seed and not args.skip_timing:
            res = run_seed(
                seed,
                questions,
                rt,
                out_dir,
                args.arms,
                args.repeats,
                mode="timing",
            )
            summary["timing_seeds"][str(seed)] = _strip_runs(res)
        else:
            res = run_seed(
                seed,
                questions,
                rt,
                out_dir,
                ["incremental_sequential"],
                1,
                mode="accuracy",
            )
            summary["accuracy_seeds"][str(seed)] = _strip_runs(res)
        print(
            f"[compose] finished seed {seed} ({'timing' if seed == args.timing_seed else 'accuracy'})",
            flush=True,
        )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[compose] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
