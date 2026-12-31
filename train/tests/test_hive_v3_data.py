import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))

from hive_h1_data import load_domain_data  # noqa: E402

V3 = ROOT / "data-gen" / "hive-v3"
MAIN_V2 = Path(r"E:\Proyectos\faku-org\cortex\data-gen\out-v2")


def test_v3_freeze_and_loader():
    freeze = json.loads((V3 / "freeze.json").read_text(encoding="utf-8"))
    assert freeze["math"]["n_concepts"] == 105
    assert freeze["biology"]["n_concepts"] == 253
    data = load_domain_data(
        MAIN_V2,
        V3 / "biology",
        theory_dir=V3 / "math-theory",
    )
    assert len(data["math"]["train_theory_examples"]) == 735
    assert len(data["math"]["val_examples"]) == 105 + 150
    assert len(data["math"]["test_parts"]["theory"]) == 210
    assert len(data["biology"]["train_pools"][0][1]) == 1771
    assert len(data["biology"]["val_examples"]) == 253
    assert len(data["biology"]["test_examples"]) == 506
    limited = load_domain_data(
        MAIN_V2,
        V3 / "biology",
        theory_dir=V3 / "math-theory",
        train_phrasings=2,
    )
    assert len(limited["math"]["train_theory_examples"]) == 210
    assert len(limited["biology"]["train_pools"][0][1]) == 506


def test_old_loader_still_uses_legacy_theory():
    bio = Path(r"E:\Proyectos\faku-org\cortex\data-gen\out-bio")
    data = load_domain_data(MAIN_V2, bio)
    assert len(data["math"]["train_theory_examples"]) == 96
    assert len(data["biology"]["test_examples"]) == 86
