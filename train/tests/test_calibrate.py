"""calibrate produce una temperatura y no empeora la NLL; ECE con 10 bins."""
import json
import subprocess
import sys

from common import TMP, TRAIN, check, make_tiny_ckpt

import torch

from router import ece, fit_temperature, router_metrics

# sintetico: logits sobreconfiados -> T > 1 y la ECE baja
g = torch.Generator().manual_seed(0)
labels = torch.randint(0, 4, (400,), generator=g)
logits = torch.randn(400, 4, generator=g) * 0.8
logits[torch.arange(400), labels] += 1.0  # senal moderada
logits = logits * 5  # sobreconfianza artificial
t = fit_temperature(logits, labels)
b, a = router_metrics(logits, labels), router_metrics(logits, labels, t)
check(t > 1.5, f"temperatura > 1 para logits sobreconfiados (T={t:.2f})")
check(a["nll"] < b["nll"] and a["ece"] < b["ece"], f"NLL {b['nll']:.3f}->{a['nll']:.3f}, ECE {b['ece']:.3f}->{a['ece']:.3f}")
check(abs(ece(torch.tensor([0.95] * 10), torch.tensor([True] * 10)) - 0.05) < 1e-6, "ECE exacto en un caso simple (10 bins)")

# CLI sobre el checkpoint diminuto
ck = make_tiny_ckpt("tiny-cal")
r = subprocess.run([sys.executable, "calibrate.py", "--ckpt", str(ck), "--device", "cpu"], cwd=TRAIN,
                   capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-600:])
check(r.returncode == 0, f"calibrate.py codigo 0 {r.stderr[-400:] if r.returncode else ''}")
cal = json.loads((TMP / "runs" / "tiny-cal" / "calibration.json").read_text())
check(0.05 <= cal["temperature"] <= 20 and cal["n"] == 160, f"calibration.json con temperatura {cal['temperature']:.3f} sobre n=160")
check(cal["nll_after"] <= cal["nll_before"] + 1e-6, "la NLL no empeora")
print("PASS test_calibrate")
