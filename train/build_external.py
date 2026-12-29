"""Arma un eval externo chico (ES) como control anti-overfit para el router.

Fuentes (todas públicas en HF):
  - GSM8K traducido al español (ericrisco/gsm8k-translated-spanish, test) -> execute
  - PopQA (akariasai/PopQA, test) -> search contra un grafo con TODOS los hechos PopQA
  - AbstentionBench / KUQ (amayuelas/KUQ, unknown=True) -> abstain

Salida en `data-gen/external/`: `examples.jsonl` (formato de `data-gen/out/test.jsonl`),
`graph.json` y `meta.json`. Se evalúa con `eval_router.py --test ... --graph ...`.

Uso (desde la raíz, venv de train con transformers+datasets):
  train/.venv/Scripts/python.exe train/build_external.py
"""

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data-gen" / "external"
N_GSM8K, N_POPQA, N_KUQ = 150, 120, 120
SEED = 1337
TRANSLATOR = "Helsinki-NLP/opus-mt-en-es"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", s.lower()).strip()


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


class Translator:
    def __init__(self, name: str = TRANSLATOR):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name)
        self.model.eval()
        self.cache: dict[str, str] = {}

    def many(self, texts: list[str], batch: int = 32, max_new: int = 192) -> list[str]:
        todo = [t for t in dict.fromkeys(texts) if t and t not in self.cache]
        for i in range(0, len(todo), batch):
            chunk = todo[i : i + batch]
            enc = self.tok(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            with self.torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new, num_beams=1)
            for src, dst in zip(
                chunk, self.tok.batch_decode(out, skip_special_tokens=True)
            ):
                self.cache[src] = dst.strip()
        return [self.cache.get(t, t) for t in texts]


def parse_gsm8k_answer(answer: str) -> str | None:
    m = re.search(r"####\s*([-0-9.,]+)", answer)
    if not m:
        return None
    raw = m.group(1).replace(",", "").strip()
    try:
        return str(int(raw))
    except ValueError:
        try:
            f = float(raw)
            return str(int(f)) if f.is_integer() else str(f)
        except ValueError:
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-gsm8k", type=int, default=N_GSM8K)
    ap.add_argument("--n-popqa", type=int, default=N_POPQA)
    ap.add_argument("--n-kuq", type=int, default=N_KUQ)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--translator", default=TRANSLATOR)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    tr = Translator(a.translator)
    examples: list[dict] = []

    # --- GSM8K (ya en español) -------------------------------------------------
    gsm = load_dataset("ericrisco/gsm8k-translated-spanish", split="test")
    picks = rng.sample(range(len(gsm)), min(a.n_gsm8k, len(gsm)))
    for j, i in enumerate(sorted(picks)):
        row = gsm[i]
        val = parse_gsm8k_answer(row["answer"])
        if val is None:
            continue
        examples.append(
            {
                "id": f"ext-gsm8k-{j:04d}",
                "family": "externo_gsm8k",
                "subtype": "word_problem",
                "split": "external",
                "prompt": row["question"].strip(),
                "target_action": "execute",
                "target_text": "",
                "verify": {
                    "kind": "script_result",
                    "expected": {"value": val, "world": None},
                },
                "entities": [],
                "source": "ericrisco/gsm8k-translated-spanish:test",
            }
        )

    # --- PopQA (preguntas traducidas, grafo completo) --------------------------
    pop = load_dataset("akariasai/PopQA", split="test")
    nodes = []
    for row in pop:
        subj, prop, obj = str(row["subj"]), str(row["prop"]), str(row["obj"])
        nodes.append(
            {
                "id": f"fact.ext.popqa.{row['id']}.{slug(prop)}",
                "type": "Conocimiento",
                "label": subj,
                "prop": prop,
                "obj": obj,
                "content": "",
                "certainty": 1,
                "tags": [slug(subj), slug(prop)],
                "split": "external",
            }
        )
    props_en = [n["prop"].replace("_", " ") for n in nodes]
    props_es = tr.many(props_en)
    for n, prop_es in zip(nodes, props_es):
        n["content"] = f"{n['label']} — {prop_es}: {n['obj']}."
    picks = rng.sample(range(len(pop)), min(a.n_popqa, len(pop)))
    qs = [str(pop[i]["question"]) for i in picks]
    subjs = [str(pop[i]["subj"]) for i in picks]
    qs_es = tr.many(qs)
    subjs_es = tr.many(subjs)
    for j, i in enumerate(picks):
        row = pop[i]
        node = next(
            n
            for n in nodes
            if n["id"] == f"fact.ext.popqa.{row['id']}.{slug(str(row['prop']))}"
        )
        prompt = qs_es[j]
        entity = str(row["subj"])
        if norm(entity) not in norm(prompt):
            if norm(subjs_es[j]) in norm(prompt):
                entity = subjs_es[j]
            else:
                prop_es = tr.many([str(row["prop"]).replace("_", " ")])[0]
                prompt = f"¿Cuál es {prop_es} de {entity}?"
        examples.append(
            {
                "id": f"ext-popqa-{j:04d}",
                "family": "externo_popqa",
                "subtype": "fact_search",
                "split": "external",
                "prompt": prompt,
                "prompt_en": str(row["question"]),
                "target_action": "search",
                "target_text": "",
                "verify": {
                    "kind": "search_query",
                    "expected": {"entity": entity, "node": node["id"]},
                },
                "entities": [entity],
                "source": "akariasai/PopQA:test",
            }
        )

    # --- AbstentionBench (slice KUQ unknown) -----------------------------------
    kuq = load_dataset(
        "amayuelas/KUQ", data_files="knowns_unknowns.jsonl", split="train"
    )
    idx = [i for i in range(len(kuq)) if bool(kuq[i]["unknown"])]
    picks = rng.sample(idx, min(a.n_kuq, len(idx)))
    kq_es = tr.many([str(kuq[i]["question"]) for i in picks])
    for j, (i, prompt) in enumerate(zip(picks, kq_es)):
        row = kuq[i]
        examples.append(
            {
                "id": f"ext-kuq-{j:04d}",
                "family": "externo_abstention",
                "subtype": str(row.get("category") or "unknown"),
                "split": "external",
                "prompt": prompt,
                "prompt_en": str(row["question"]),
                "target_action": "abstain",
                "target_text": "",
                "verify": {"kind": "abstain", "expected": None},
                "entities": [],
                "source": "amayuelas/KUQ(AbstentionBench slice):unknown",
            }
        )

    data = [
        dict(
            row,
            family=row["family"],
            subtype=row["subtype"],
            split=row.get("split", "external"),
            id=row["id"],
        )
        for row in (
            json.loads(line) for line in []
        )  # noop: keep examples in insertion order
    ]
    (out / "examples.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples),
        encoding="utf-8",
    )
    (out / "graph.json").write_text(
        json.dumps({"schema": 1, "nodes": nodes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    meta = {
        "seed": a.seed,
        "translator": a.translator,
        "counts": {
            "gsm8k_execute": sum(e["family"] == "externo_gsm8k" for e in examples),
            "popqa_search": sum(e["family"] == "externo_popqa" for e in examples),
            "kuq_abstain": sum(e["family"] == "externo_abstention" for e in examples),
            "graph_nodes": len(nodes),
        },
        "sources": {
            "gsm8k": "ericrisco/gsm8k-translated-spanish (test); original openai/gsm8k MIT",
            "popqa": "akariasai/PopQA (test); check dataset card license",
            "abstentionbench_kuq": "amayuelas/KUQ via facebook/AbstentionBench (slice unknown=True); AbstentionBench CC-BY-NC-4.0",
        },
        "note": "External control only, never trained on. Prompts translated EN->ES with the local NMT model; only action/retrieval/abstention accuracy is comparable in spirit to the synthetic benchmark.",
    }
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
