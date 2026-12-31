"""CPU tests for the Hive compose plan validator."""

from common import check

from hive_compose import (
    PlanError,
    _prepare_dependent_prompt,
    run_question,
    validate_plan,
)


def expect_plan_error(parts, word):
    try:
        validate_plan(parts)
    except PlanError as e:
        check(word in str(e), f"plan error mentions {word!r}: {e}")
        return
    raise AssertionError(f"expected PlanError with {word!r}")


p1 = {
    "id": "p1",
    "module": "biology",
    "prompt": "cuantas camaras tiene el corazon",
    "depends_on": [],
    "gold_answer": "4",
}
p2 = {
    "id": "p2",
    "module": "arithmetic",
    "prompt": "cuanto es {dep} + 2",
    "depends_on": ["p1"],
    "gold_answer": "6",
}
ordered = validate_plan([p1, p2])
check([p["id"] for p in ordered] == ["p1", "p2"], "valid plan preserves order")
ordered_rev = validate_plan([p2, p1])
check(
    [p["id"] for p in ordered_rev] == ["p1", "p2"],
    "valid plan is topological regardless of input order",
)

unknown_module = dict(p1, id="x", module="chemistry")
expect_plan_error([unknown_module], "unknown module")

unknown_dep = dict(p2, id="x", depends_on=["missing"])
expect_plan_error([p1, unknown_dep], "unknown dependency")

cycle_a = {
    "id": "a",
    "module": "biology",
    "prompt": "a",
    "depends_on": ["b"],
    "gold_answer": "1",
}
cycle_b = {
    "id": "b",
    "module": "arithmetic",
    "prompt": "b",
    "depends_on": ["a"],
    "gold_answer": "2",
}
expect_plan_error([cycle_a, cycle_b], "cycle")

self_cycle = dict(p1, id="s", depends_on=["s"])
expect_plan_error([self_cycle], "itself")

duplicate = [p1, dict(p1, prompt="other")]
expect_plan_error(duplicate, "duplicate")

expect_plan_error([], "non-empty")
expect_plan_error(
    [dict(p1, depends_on="p2")],
    "depends_on",
)

# Dependency output is passed through; failed or non-numeric output abstains.
prompt, deps, err = _prepare_dependent_prompt(
    p2,
    {
        "p1": {
            "finish_abs": 1.0,
            "abstained": False,
            "failed": False,
            "output_value": "48",
        }
    },
)
check(err is None and prompt == "cuanto es 48 + 2", "uses model output not gold")
check(deps == {"p1": "48"}, "records dependency input")
_, _, err = _prepare_dependent_prompt(
    p2,
    {
        "p1": {
            "finish_abs": 1.0,
            "abstained": True,
            "failed": True,
            "output_value": None,
        }
    },
)
check(err is not None and "failed or abstained" in err, "failed dep abstains")
_, _, err = _prepare_dependent_prompt(
    p2,
    {
        "p1": {
            "finish_abs": 1.0,
            "abstained": False,
            "failed": False,
            "output_value": "cuarenta",
        }
    },
)
check(err is not None and "not a numeric token" in err, "nonnumeric dep abstains")


class FakeState:
    def __init__(self, text):
        self.text_value = text
        self.out = [1]
        self.done = False
        self.prefilled = False

    def prefill(self):
        self.prefilled = True

    def step(self):
        self.done = True

    def text(self):
        return self.text_value


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def bio_state(self, prompt, start_abs):
        self.calls.append(("biology", prompt))
        return FakeState("cuarenta")

    def arith_state(self, prompt, start_abs):
        self.calls.append(("arithmetic", prompt))
        return FakeState("return '0';")

    @staticmethod
    def run_sandbox(script):
        return {"ok": True, "result": "0"}


fake = FakeRuntime()
res = run_question(
    fake,
    {"id": "q", "kind": "dependent", "gold_plan": [p1, p2]},
    "incremental_sequential",
)
records = {p["id"]: p for p in res["parts"]}
check(records["p1"]["action"] == "answer", "part 1 runs")
check(
    records["p2"]["action"] == "abstain" and records["p2"]["abstained"],
    "dependent part abstains when dependency output is non-numeric",
)
check(
    all(call[0] == "biology" for call in fake.calls),
    "dependent arithmetic is not executed after bad dependency output",
)
check(
    records["p2"]["finish_abs"] >= records["p1"]["finish_abs"],
    "abstained dependent finishes after dependency finished",
)
print("PASS test_hive_compose")
