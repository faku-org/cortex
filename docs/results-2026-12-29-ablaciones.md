# Ablaciones (#33) y baseline d1 (#34) — 2026-12-29

Mismo test que `router-125m-v2`: `data-gen/out-v2/test.jsonl` (n=600; 150 por familia). Crudos en `runs/answer-abstain-125m-v2/`, `runs/router-125m-v2/variants/eval-nograph.json` y `runs/eval-d1/`. La bitácora de runs está en [runs.md](runs.md).

## Ablaciones (#33)

### `answer_only + abstain` (`answer-abstain-125m-v2`)

- Mismo `base-125m-v2`, mismos 3000 pasos, batch 16×2, lr 1e-4, mix `sft=0.6, corpus=0.25, stories=0.15` y seed 1337 que `router-125m-v2`.
- Sin tools ni grafo: `sft.py --mode answer_abstain` pasa todo ejemplo con respuesta a `answer` (`to_no_tools`), deja `abstain`, y mete los hechos `held_out` de train al corpus LM. El test se transforma igual: los targets `search`/`execute` pasan a `answer` con su respuesta esperada; `abstain` queda.
- Entrenamiento: el primer intento con `torch.compile` cayó a ~3–8k tok/s después del paso ~450 (sin causa confirmada); se reanudó desde el paso 1000 con `--no-compile` a ~46k tok/s. Best val 2.780 en paso 1200; T=2.0246.
- Eval (`eval_router.py --mode answer_abstain`, n=600): exactitud 28.8%, acción 93.0% (solo `answer`/`abstain`), alucinaciones 68.2% (409), abstenciones correctas 86.7%, ECE acción 0.021, ECE resultado 0.642.

### `router` sin grafo

- `router-125m-v2` sin reentrenar: `eval_router.py --without-graph` excluye `search` del ruteo; el grafo de verificación queda igual. Decodificación base (sin `copy-constraint`/`search-check`).
- Eval (n=600): exactitud 55.7%, acción 85.8%, alucinaciones 18.2% (109), abstenciones correctas 91.1%, ECE acción 0.076, ECE resultado 0.377, scripts inválidos 6.

### Tabla comparativa (test v2, n=600)

| Modelo                               | Exactitud | Acción | Alucinaciones | Abst. correctas | ECE acción | ECE resultado |
| ------------------------------------ | --------: | -----: | ------------: | --------------: | ---------: | ------------: |
| `router-125m-v2` base                |     56.5% |  86.7% |    10.8% (65) |           89.4% |      0.061 |         0.314 |
| `router-125m-v2` copy+check          | **76.3%** |  86.7% | **8.8%** (53) |           96.1% |      0.061 |         0.117 |
| `router-125m-v2` sin grafo (base)    |     55.7% |  85.8% |   18.2% (109) |           91.1% |      0.076 |         0.377 |
| `answer-abstain-125m-v2`             |     28.8% | 93.0%* |   68.2% (409) |           86.7% |      0.021 |         0.642 |
| `answer-125m-v1` (referencia previa) |      3.1% |    n/a |   96.9% (155) |              0% |        n/a |           n/a |

\* Solo hay dos acciones posibles (`answer`/`abstain`); no es comparable con el 86.7% de 4 clases del router.

Por familia (exactitud):

| Modelo                            | Aritmética | Code Mode | Hechos | Imposibles |
| --------------------------------- | ---------: | --------: | -----: | ---------: |
| `router-125m-v2` base             |      50.7% |     62.0% |  13.3% |       100% |
| `router-125m-v2` copy+check       |      84.0% |     92.0% |  29.3% |       100% |
| `router-125m-v2` sin grafo (base) |      50.7% |     62.0% |  10.0% |       100% |
| `answer-abstain-125m-v2`          |       1.3% |      8.7% |   5.3% |       100% |

Lectura:

- La abstención sola sube la línea base de 3.1% a 28.8% de exactitud pero no resuelve aritmética (1.3%) ni Code Mode (8.7%): sin tools, el modelo de 124M no calcula ni consulta listas. La alucinación baja de 96.9% a 68.2%, todavía lejos del 8.8% del router con tools.
- Quitar el grafo al router casi no mueve la exactitud global (56.5% → 55.7%) pero duplica las alucinaciones (10.8% → 18.2%): en este test los hechos `held_out` son 60/600 y el router ya elegía `search` en ~53% de ellos; el grafo aporta sobre todo abstenerse/responder mejor en hechos y bajar inválidos (8 → 6 scripts acá por azar de decodificación).
- El salto grande de exactitud viene de `execute` + copia de literales, no del grafo: `copy+check` 76.3% contra 56.5% base.

## Baseline d1 (#34)

Pregunta `choice` de 4 acciones (`answer`/`search`/`execute`/`abstain`) al endpoint System One, mismo test v2 (n=600), zero-shot, mismas descripciones para todos los modelos. Prompt exacto en `train/eval_d1.py` (`INSTRUCTIONS`, `CRITERIA`). Crudos: `runs/eval-d1/`.

| Modelo                            | Runtime       |    Acción | ECE acción |  Aritmética | Code Mode | Hechos | Imposibles |
| --------------------------------- | ------------- | --------: | ---------: | ----------: | --------: | -----: | ---------: |
| `router-125m-v2` (referencia)     | PyTorch local |     86.7% |      0.061 | 100% acción |      100% |  46.7% |       100% |
| `d1-omni-600M` (Q8_0)             | llama.cpp CPU |     45.5% |      0.208 |       48.0% |     13.3% |  38.7% |      82.0% |
| `d1-Omni-2B` (Q4_K_M)             | llama.cpp GPU |     54.0% |      0.169 |       83.3% |      2.0% |  30.7% |       100% |
| `jev-1.16` (OpenCode Go)          | API OpenCode  |     76.5% |      0.068 |        100% |     70.0% |  36.7% |      99.3% |
| `gemini-decision-2` (OpenCode Go) | API OpenCode  |     78.8% |      0.080 |        100% |     92.7% |  22.7% |       100% |
| `d1.2` (hosted)                   | API Liquid    | pendiente |          — |           — |         — |      — |          — |

- d1-Omni (ambos) es zero-shot: no vio el generador sintético ni el contrato de acciones. `d1-Omni-2B` acierta más la acción que el 600M (54.0% vs 45.5%) y calibra mejor (ECE 0.169 vs 0.208), pero casi no elige `execute` en Code Mode (2.0%).
- El 600M elige `search` de más (137 predicciones para 60 targets; precision 0.34, recall 0.78) y `answer` casi nunca (12 predicciones para 60 targets; recall 0.02).
- **OpenCode Go** (`https://opencode.ai/inference/go/systemone/v1/systemone`, credencial OAuth activa de OpenCode con `eval_d1.py --auth-from-opencode`): `jev-1.16` 76.5% de acción / ECE 0.068 y `gemini-decision-2` 78.8% / ECE 0.080; ambos superan a d1-Omni local (45.5% / 54.0%) y quedan debajo del router v2 (86.7% / 0.061). `jev-1.16` sobre-elige `search` (151 pred para 60 targets; recall 0.90, precision 0.36) y no acierta `hechos/in_weights` (0%), aunque `held_out` 90%; `gemini-decision-2` casi no elige `search` (10 pred, recall 0.08) y manda `held_out` a `abstain` (8.3% en `held_out`, 96.7% en `unknown`, 99.4% de recall en `abstain`). Ninguno elige `answer` en los 60 casos (recall 0).
- El endpoint Console de OpenCode (`/inference/systemone`) con `jev-1.14`, `gemini-decision-1` y `gpt-6-luna-decision` devolvió HTTP 402 por balance vacío; en Go los modelos disponibles fueron `jev-1.16` y `gemini-decision-2`.
- **Pendiente**: `d1.2` hosted requiere `LIQUID_API_KEY` (no está en el entorno). El script ya soporta `--endpoint https://api.liquid.ai/decisions/v1/systemone --model d1.2 --api-key-env LIQUID_API_KEY`; falta la clave para correrlo.
