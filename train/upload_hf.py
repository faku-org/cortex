"""Publica un checkpoint de Córtex (formato train.py: {model, config}) en Hugging Face.

El Space `fakusys/cortex-demo` descarga `best.pt` del repo de modelo `wefaber/cortex-124m`
(configurable con CORTEX_MODEL_REPO) y espera las claves `model` y `config.model`.

Uso (desde la raíz):
  set HF_TOKEN=...            # token con permiso de escritura en la org wefaber
  train/.venv/Scripts/python.exe train/upload_hf.py --ckpt runs/router-125m-v2/ckpt/best.pt
  train/.venv/Scripts/python.exe train/upload_hf.py --ckpt ... --repo wefaber/cortex-124m --private
"""

import argparse
import json
from pathlib import Path

import torch


def model_card(ck: dict) -> str:
    cfg = ck.get("config", {})
    sft = cfg.get("sft", {})
    t = cfg.get("train", {})
    lines = [
        "---",
        "license: apache-2.0",
        "library_name: pytorch",
        "tags:",
        "- cortex",
        "- action-router",
        "- pytorch",
        "---",
        "",
        "# Cortex 124M action router",
        "",
        "Decoder-only transformer (124M) fine-tuned to choose its first token among four actions:",
        "`answer` (from weights), `search` (external graph), `execute` (short JS script) or `abstain`.",
        "",
        "`best.pt` is a `torch.load` checkpoint with `{model, config, step, best_val, opt}`.",
        "Load it with the model definition from `train/model.py` + `train/actions.py` in the Cortex repo.",
        "",
        "## Training config",
        "",
        "```json",
        json.dumps(
            {"model": cfg.get("model"), "sft": sft, "train": t},
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
        "## License",
        "",
        "The weights and the code are released under the Apache License 2.0.",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="runs/<id>/ckpt/best.pt")
    ap.add_argument("--repo", default="wefaber/cortex-124m", help="model repo id")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--commit-message", default="Add Cortex router checkpoint")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    p = Path(a.ckpt)
    if not p.is_file():
        raise SystemExit(f"no existe {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    missing = [k for k in ("model", "config") if k not in ck]
    if missing:
        raise SystemExit(f"checkpoint sin claves {missing}: {p}")
    if "model" not in ck["config"]:
        raise SystemExit("config sin config.model; el Space no lo puede cargar")
    card = model_card(ck)
    print(
        f"ckpt={p} ({p.stat().st_size / 1e9:.2f} GB) step={ck.get('step')} best_val={ck.get('best_val')}"
    )
    print(f"repo={a.repo} private={a.private}")
    if a.dry_run:
        print("dry-run: no se sube nada")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=a.repo, repo_type="model", private=a.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(p),
        path_in_repo="best.pt",
        repo_id=a.repo,
        repo_type="model",
        commit_message=a.commit_message,
    )
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=a.repo,
        repo_type="model",
        commit_message="Add model card",
    )
    print(f"-> https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
