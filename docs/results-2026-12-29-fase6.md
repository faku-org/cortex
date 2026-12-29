# Resultados fase 6 (2026-12-29)

Cierre de #28, #29, #32 y #35 (y estado de #34). Todo lo nuevo se entrena/evalúa con `router-125m-v2-ext`, un fine-tune corto de `router-125m-v2-copy` con formatos naturales agregados al SFT y dev. Crudos locales en `runs/router-125m-v2-ext/` (no versionado).

## #28 Generalización externa del router

Cambios:

- `train/build_augment.py` genera ejemplos con formato natural sobre el mundo sintético de `data-gen/out-v2` (sin tocar el eval externo):
  - `aug_wordproblem`: 260 train / 60 val problemas de texto en español (sumas, restas, multiplicaciones, porcentajes, velocidad) con script BigInt verificable.
  - `aug_factquestion`: 400 train / 60 val preguntas naturales sobre nodos del grafo (train/val) → `search`.
  - `aug_abstain`: 140+140 train / 50+50 val preguntas futuras, de opinión y entidades inventadas → `abstain` (las `unknown` alimentan la traza `not_found`).
- `train/sft.py --extra-data <jsonl>` suma esos ejemplos al `train.jsonl` (repetible; queda en config y resume).
- Run `router-125m-v2-ext`: init `runs/router-125m-v2-copy/ckpt/best.pt`, `data-gen/out-v2` + `augment-train.jsonl` (4940 ejemplos), 2000 pasos, batch 16×2, lr 5e-5, `--copy-weight 2 --not-found-frac 0.05`, `--compile`. Mejor val loss 0.3373 (paso 1800), acc_action val 0.852–0.862.

Eval externa (`data-gen/external/examples.jsonl`, n=386, sin `--copy-constraint` ni `--search-check`; gramática y KV cache por defecto):

| métrica                   | `router-125m-v2-copy` | `router-125m-v2-ext` |
| ------------------------- | --------------------: | -------------------: |
| exactitud                 |                 30.3% |                30.1% |
| acción correcta           |                 39.4% |            **69.4%** |
| alucinaciones             |                 11.1% |             **3.6%** |
| scripts inválidos         |                     4 |                    8 |
| ECE acción                |                 0.209 |            **0.116** |
| ECE resultado (calibrada) |                0.300* |            **0.274** |

\* `ece_outcome` con la confianza de acción; ver #32.

Por familia (acción correcta):

| familia                 | antes |   después |
| ----------------------- | ----: | --------: |
| GSM8K-es (`execute`)    |  2.0% | **52.7%** |
| PopQA (`search`)        | 65.0% | **85.8%** |
| KUQ unknown (`abstain`) | 59.2% | **73.3%** |

Lectura: el router ahora elige la acción correcta en el mundo externo; la exactitud sigue plana porque un 124M sin SFT de razonamiento no resuelve GSM8K (0%) y el retrieval PopQA tiene recall bajo por nombres traducidos. Lo que se arregló es el ruteo y la abstención, no el conocimiento ni el cálculo.

Eval sintética (`data-gen/out-v2/test.jsonl`, n=600, base):

| métrica           | `router-125m-v2-copy` | `router-125m-v2-ext` |
| ----------------- | --------------------: | -------------------: |
| exactitud         |                 60.0% |            **62.8%** |
| acción            |                 85.3% |                85.7% |
| alucinaciones     |                  8.7% |             **4.8%** |
| scripts inválidos |                     9 |                **5** |
| ECE acción        |                 0.070 |                0.070 |

## #29 Calibración externa

El método elegido suma formatos al dev: `augment-val.jsonl` (220 ejemplos naturales) se concatena con `val.jsonl` en `calibrate.py --val ... --val ...`.

- Temperatura solo con `val.jsonl`: T = 2.739 (n=600), ECE dev 0.083.
- Temperatura con `val.jsonl` + `augment-val.jsonl`: **T = 2.376** (n=820), ECE dev 0.058 → `calibration.json` del run.
- ECE de acción en externo con esa T: **0.116** (era 0.209 con `router-125m-v2-copy` y 0.32 en el control original de `results-2026-12-27.md`).

## #32 Confianza del resultado final

Se define `result_confidence` = probabilidad calibrada de que `verify.ok` sea verdadero tras el loop completo, ajustada con una regresión logística post-hoc en dev (`train/result_cal.py`, `train/calibrate_result.py`).

- Features elegidas: `[conf, not_found]` (confianza de acción y flag de búsqueda sin resultado). Se probaron 10 features (probs por acción, entropía, flags): daban ECE 0.035 en dev, 0.062 en sintético pero **0.503 en externo** (sobreajuste al dev sintético); la versión de 2 features transfiere.
- Dev usado: `val.jsonl` + `augment-val.jsonl` (n=820; exactitud 61.1%).
- `eval_router.py` carga `<run>/result_calibration.json` (o `--result-calibration`) y reporta `ece_result` además de `ece_outcome`.

ECE de resultado (`ece_outcome` acción vs `ece_result` calibrada):

| eval                 | ECE acción (`ece_outcome`) | ECE resultado (`ece_result`) |
| -------------------- | -------------------------: | ---------------------------: |
| sintético v2 (n=600) |                      0.264 |                    **0.028** |
| externo (n=386)      |                      0.323 |                    **0.274** |
| baseline 2026-11-17  |                      0.475 |                            — |

Ambas evaluaciones quedan por debajo de 0.475. El detalle honesto: el 2-feature transfiere porque es conservador, no porque la confianza de acción esté bien calibrada; en externo la precisión de acción sigue siendo el techo.

## #35 Cortex como `RESPONDER=local` en el evaluador de WeGraph

- `train/serve_openai.py`: servidor HTTP mínimo OpenAI-compatible (`/v1/models`, `/v1/chat/completions` con y sin stream SSE) que carga un checkpoint/router de Cortex y devuelve `final` como `message.content`, con `usage` y metadata `cortex` (acción, confianza, not_found).
- Corrida real contra `router-125m-v2-ext` (WeGraph `0.15.0`, `bun run eval`, Clef mock, graph v1):
  `RESPONDER=local RESPONDER_MODEL=router-125m-v2-ext LOCAL_BASE_URL=http://127.0.0.1:8787/v1 bun run eval`
- Salida (guardada en [wegraph-eval-cortex-2026-12-29.json](wegraph-eval-cortex-2026-12-29.json)):
  A/B diseño UI 44%→44% coherencia, error avoidance 100%→100%, tokens 1221→3107, turns 4→4; stack 100%→100%, 259→2564, 4→4; error recurrente 100%→100%, 314→2910, 4→4; multi-turno 44%→44%, 100%→100%, 4513→14459, 12→12.
- Lectura: el evaluador corre de punta a punta con un checkpoint de Cortex y produce las mismas métricas, pero un router de 124M no es un asistente de código: no completa turnos usables y el contexto MCP solo suma tokens. Sirve como integración y baseline, no como modelo del evaluador.

## #34 Comparación con d1.2

`d1-Omni` (600M/2B) ya estaba en [results-2026-12-29-ablaciones.md](results-2026-12-29-ablaciones.md). `d1.2` no se pudo correr: `LIQUID_API_KEY` no está en el entorno ni en `.env` de este repo. `train/eval_d1.py` ya soporta el endpoint:

```bash
train/.venv/Scripts/python.exe train/eval_d1.py --endpoint https://api.liquid.ai/decisions/v1/systemone --model d1.2 --api-key-env LIQUID_API_KEY --test data-gen/out-v2/test.jsonl --out runs/eval-d1/d1.2.json
```

## Reproducir

```powershell
# desde la raiz
train/.venv/Scripts/python.exe train/build_augment.py
cd train
$env:PYTHONPATH="."
.venv/Scripts/python.exe sft.py --init ../runs/router-125m-v2-copy/ckpt/best.pt --run-id router-125m-v2-ext --data-dir ../data-gen/out-v2 --max-steps 2000 --lr 5e-5 --min-lr 5e-6 --copy-weight 2 --not-found-frac 0.05 --extra-data ../data-gen/out-v2/augment-train.jsonl --compile
.venv/Scripts/python.exe calibrate.py --ckpt ../runs/router-125m-v2-ext/ckpt/best.pt --val ../data-gen/out-v2/val.jsonl --val ../data-gen/out-v2/augment-val.jsonl
.venv/Scripts/python.exe calibrate_result.py --ckpt ../runs/router-125m-v2-ext/ckpt/best.pt --val ../data-gen/out-v2/val.jsonl --val ../data-gen/out-v2/augment-val.jsonl
.venv/Scripts/python.exe eval_router.py --ckpt ../runs/router-125m-v2-ext/ckpt/best.pt --test ../data-gen/out-v2/test.jsonl --graph ../data-gen/out-v2/graph.json
.venv/Scripts/python.exe eval_router.py --ckpt ../runs/router-125m-v2-ext/ckpt/best.pt --test ../data-gen/external/examples.jsonl --graph ../data-gen/external/graph.json --out ../runs/router-125m-v2-ext/external/eval-ext.json --variant external-ext

# servidor para WeGraph (otra terminal, desde la raiz)
$env:PYTHONPATH="train"; train/.venv/Scripts/python.exe train/serve_openai.py --ckpt runs/router-125m-v2-ext/ckpt/best.pt --graph data-gen/out-v2/graph.json --port 8787
# en E:\Proyectos\WeFaber\herramientas\wegraph
$env:RESPONDER="local"; $env:RESPONDER_MODEL="router-125m-v2-ext"; $env:LOCAL_BASE_URL="http://127.0.0.1:8787/v1"; bun run eval
```
