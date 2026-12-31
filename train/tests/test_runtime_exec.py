"""Sandbox roundtrip: a valid script must execute and return its result.

Regression test for the P2b arithmetic failure: without node_modules the
QuickJS Worker fails every run with "The sandbox ended with an error"
while validation still passes, silently zeroing execute accuracy.
"""

from common import check

from runtime import exec_script

code = 'return String(BigInt("2") + BigInt("3"));'

validated = exec_script(code, None, "validate")
check(validated.get("ok") is True, "known script validates")

ran = exec_script(code, None, "run", None)
check(ran.get("ok") is True, f"known script runs, got {ran!r}")
check(str(ran.get("result")) == "5", "sandbox returns the computed result")

print("runtime exec tests ok")
