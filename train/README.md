# train

Entrenamiento PyTorch de la línea base (~124M, decoder-only, TinyStories, tokenizer GPT-2). Python 3.12 + PyTorch cu130 (la RTX 5070 es Blackwell, sm_120; necesita cu130 o más nuevo).

## Venv

Desde la raíz del repo:

```powershell
uv venv train/.venv --python 3.12
uv pip install --python train/.venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python train/.venv/Scripts/python.exe datasets tiktoken pyyaml
```

O reproducir exacto: `uv pip install --python train/.venv/Scripts/python.exe -r train/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match`.

## Verificar GPU

```powershell
train/.venv/Scripts/python.exe train/verify_gpu.py
```

Imprime versión de torch, `cuda.is_available()`, nombre de la GPU y corre una matmul bf16 en cuda.

## Smoke test (200 pasos)

```powershell
cd train
$env:PYTHONPATH="."; .venv/Scripts/python.exe train.py --run-id smoke
```

Opciones: `--config <json>`, `--run-id`, `--max-steps N`, `--grad-checkpointing`, `--ckpt-interval N`, `--resume`. La primera corrida descarga y tokeniza TinyStories (40k historias train, 2k val) a `train/data/` (ignorado por git).

Resultado de referencia (RTX 5070 12 GB, micro-batch 8 x ctx 512 x accum 4 = 16 384 tok/paso): ~46k tokens/s, VRAM pico 6.55 GB, val loss 4.64 -> 3.75 en 200 pasos.

## Config

`configs/base-125m.json`: modelo (12 capas, 768, 12 cabezas, ctx 512, vocab 50304) e hiperparámetros (AdamW, cosine LR con warmup, bf16, `grad_checkpointing`, `compile`).

## Logging (contrato fijo, lo consume la UI)

Cada run escribe en `runs/<run_id>/` (raíz del repo, ignorado por git):

- `config.json`: hiperparámetros + `n_params`.
- `metrics.jsonl`: una línea por paso, flush por línea:
  `{"run","step","t","split":"train"|"val","loss","ppl","lr","tokens_per_s","vram_gb"}`.
  Las líneas `val` se emiten cada `eval_interval` pasos y en el último; `tokens_per_s` y `vram_gb` repiten el último valor de train.

## Checkpoints y resume

Cada run guarda en `runs/<run_id>/ckpt/` (escritura atómica: `.tmp` + rename):

- `last.pt`: modelo, optimizer, step, RNG (numpy/torch/cuda), `best_val` y config. Cada `ckpt_interval` pasos (default 1000, o `--ckpt-interval N`) y al terminar.
- `best.pt`: mejor val loss (se actualiza en cada eval).

Retomar: `train.py --run-id <id> --resume` (usa la config guardada en `last.pt`; `--max-steps` extiende/pisa). Descarta de `metrics.jsonl` las líneas con `step` posterior al checkpoint y sigue agregando, sin huecos ni duplicados. El RNG de datos se restaura: la continuación es determinista (mismo loss que el run sin corte).

## Dataset completo

`data.train_stories: null` = TinyStories completo (2.12M historias, 473 992 236 tokens). Se tokeniza una vez (~3 min) a `train/data/train-full.bin` (escritura atómica) y se reusa.

## Run largo: base-125m-v1

Config `configs/base-125m-full.json`: dataset completo, 1 epoch = 28 930 pasos (473 992 236 / 16 384), warmup 578 (~2%), eval cada 500, ckpt cada 1000. ETA ~2 h 50 min a ~46k tok/s.

Lanzar desacoplado (sobrevive a la sesión), desde la raíz del repo:

```powershell
mkdir runs/base-125m-v1
Start-Process -FilePath "$PWD\train\.venv\Scripts\python.exe" `
  -ArgumentList 'train.py','--config','configs\base-125m-full.json','--run-id','base-125m-v1' `
  -WorkingDirectory "$PWD\train" -WindowStyle Hidden `
  -RedirectStandardOutput "$PWD\runs\base-125m-v1\train.log" `
  -RedirectStandardError "$PWD\runs\base-125m-v1\train.err.log" -PassThru
```

Seguir: `Get-Content runs/base-125m-v1/train.log -Tail 5 -Wait`.

Parar: `taskkill /PID <pid> /T /F` (el PID es el del launcher del venv; `/T` mata el hijo). Retomar desde el último checkpoint: mismo `Start-Process` agregando `'--resume'` a los argumentos (sin `--config`).

## Router de acciones (fase 5)

Todo corre desde `train/` con `PYTHONPATH=.` y el venv; necesita `bun` (el runtime llama al sandbox de `data-gen/` por subprocess). Carga cualquier checkpoint con el formato de `train.py` (`{model, config, ...}`), incluido `runs/base-125m-v1/ckpt/best.pt`.

| Archivo                                 | Qué hace                                                                                                                                                          |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `actions.py`                            | Ids de los tokens especiales y carga de checkpoints (extiende wte/head si el vocab es chico).                                                                     |
| `sft_format.py`                         | Formato SFT, máscara de loss y peso extra en el token de acción.                                                                                                  |
| `sft.py`                                | Fine-tuning desde `--init`; mezcla `sft` + `corpus` + `stories`; loguea `train`/`val`/`router`.                                                                   |
| `router.py`                             | Softmax restringido a las 4 acciones, ECE (10 bins), precision/recall, temperature scaling.                                                                       |
| `calibrate.py`                          | Ajusta la temperatura sobre `val.jsonl` y escribe `runs/<id>/calibration.json`.                                                                                   |
| `runtime.py`                            | Loop de acciones: router -> texto -> `search` (BM25 local o WeGraph) / `execute` (gramática + valida + QuickJS) -> resultado -> respuesta.                        |
| `copyconstraint.py`                     | Máscaras de copia (`ScriptCopy`, `QueryCopy`) para `--copy-constraint`.                                                                                           |
| `wegraph.py`                            | Cliente MCP real (`search_graph`, `get_node`) y retriever para `--retrieval wegraph`.                                                                             |
| `grammar.py` / `grammar-oracle.ts`      | Máscara de gramática de JavaScript por token (oráculo Babel persistente en Bun) para `execute`; se combina con la copia.                                          |
| `eval_router.py`                        | Corre el runtime sobre `test.jsonl`, puntúa con `data-gen/verify.ts`, escribe `runs/<id>/eval.json`.                                                              |
| `build_augment.py`                      | Genera `augment-{train,val}.jsonl` en `data-gen/out-v2` con formatos naturales (word problems, preguntas de hecho, abstención) para SFT/dev.                      |
| `sft.py --extra-data <jsonl>`           | Suma ejemplos extra al `train.jsonl` (repetible; queda en config y resume).                                                                                       |
| `calibrate_result.py` / `result_cal.py` | Ajusta la confianza del resultado final (logística sobre `conf` + `not_found`) y escribe `<run>/result_calibration.json` (`eval_router.py` reporta `ece_result`). |
| `serve_openai.py`                       | Servidor OpenAI-compatible (`/v1/models`, `/v1/chat/completions`, stream SSE) para correr el evaluador de WeGraph con `RESPONDER=local`.                          |

### Tokens y formato

Ids (dentro del vocab padeado a 50304, por encima de `<|endoftext|>` = 50256): `<|answer|>` 50258, `<|search|>` 50259, `<|execute|>` 50260, `<|abstain|>` 50261, `<|result|>` 50262, `<|end|>` 50263. Las filas nuevas de wte/head arrancan con la media de los embeddings de los 50257 tokens reales.

```
answer : P <|answer|> T <|end|>
abstain: P <|abstain|> <|end|>
search : P <|search|> Q <|end|> <|result|> R <|answer|> A <|end|>
execute: P <|execute|> S <|end|> <|result|> R <|answer|> A <|end|>
not_found: P <|search|> Q <|end|> <|result|> not_found <|abstain|> <|end|>
```

El primer token generado es la acción. Loss sobre acción, Q/S/T, `<|end|>` y `<|answer|> A <|end|>`; sin loss sobre el prompt ni sobre `<|result|> R` (lo inyecta el runtime). `--action-weight` (default 5) pesa la posición de la acción. `--copy-weight` (default 1) multiplica el loss de los tokens de literales/consulta que copian texto del prompt (`sft_format.Sample.copy`, misma regla que `copyconstraint`). `--not-found-frac` (default 0) mezcla en SFT (modo router) una fracción de trazas `not_found` armadas desde `hechos/unknown` para que el modelo aprenda a abstenerse tras un `search` sin resultado. En `search`, R son 3 tarjetas `[id] contenido` (la esperada + 2 distractores) y A es el contenido de la esperada; en `execute`, R es el resultado JSON y A ese valor como texto.

### SFT real

```powershell
cd train
$env:PYTHONPATH="."
.venv/Scripts/python.exe sft.py --init ../runs/base-125m-v1/ckpt/best.pt --run-id router-125m-v1 --max-steps 1500
.venv/Scripts/python.exe calibrate.py --ckpt ../runs/router-125m-v1/ckpt/best.pt
.venv/Scripts/python.exe eval_router.py --ckpt ../runs/router-125m-v1/ckpt/best.pt
```

Mezcla por secuencia `--mix sft=0.6,corpus=0.25,stories=0.15`; `--stories-n 0` apaga TinyStories. El `corpus.jsonl` entra como LM plano (los hechos `in_weights` tienen que quedar en los pesos). Las líneas `split: "router"` de `metrics.jsonl` (`acc_action`, `ece`, `per_action`, `temperature`, `ece_calibrated`) las ignora `isMetric`; tipos en `shared/types.ts` (`RouterMetric`). El run v2 con copia y `not_found` aprendidos es `router-125m-v2-copy` (`--copy-weight 2 --not-found-frac 0.05`).

### Fase 6: router vs línea base (comparación justa)

Dos SFT desde el mismo `best.pt` de `base-125m-v1`, con **los mismos pasos, batch, lr, mezcla, seed y TinyStories**; solo cambia `--mode`. Ambos se evalúan sobre el mismo `test.jsonl` con `data-gen/verify.ts`.

```powershell
cd train
$env:PYTHONPATH="."
$base = "../runs/base-125m-v1/ckpt/best.pt"
# router (default --mode router)
.venv/Scripts/python.exe sft.py --init $base --run-id router-125m-v1 --max-steps 1500
.venv/Scripts/python.exe calibrate.py --ckpt ../runs/router-125m-v1/ckpt/best.pt
.venv/Scripts/python.exe eval_router.py --ckpt ../runs/router-125m-v1/ckpt/best.pt
# línea base: un modelo que siempre responde
.venv/Scripts/python.exe sft.py --init $base --run-id answer-125m-v1 --max-steps 1500 --mode answer_only
.venv/Scripts/python.exe eval_router.py --ckpt ../runs/answer-125m-v1/ckpt/best.pt --mode answer_only
# tabla lado a lado -> runs/compare-<fecha>.md
.venv/Scripts/python.exe compare.py ../runs/router-125m-v1/eval.json ../runs/answer-125m-v1/eval.json
```

Qué es `answer_only`:

- Formato `P \n T <|end|>`, sin tokens de acción ni `<|result|>`. T es la respuesta final directa: el valor del hecho (`held_out`; se recupera del enunciado del nodo, `sft_format.fact_value`), `target_text` (`in_weights`, aritmética fácil), el valor del resultado (aritmética difícil y codemode, misma serialización que A en el router: strings crudos, lo demás JSON).
- Los `unknown` e imposibles no tienen respuesta y quedan fuera del SFT. El modelo nunca aprende a abstenerse.
- Los enunciados de los hechos `held_out` de train entran al corpus LM (conocimiento en pesos; el router los tiene solo en el grafo). Es lo que contrasta la hipótesis 1.
- Misma mezcla `--mix` y mismos pasos/batch; las secuencias `sft` salen del subconjunto con respuesta (700 de 1000 ejemplos de train). No loguea líneas `router`; el val loss es sobre el subconjunto con respuesta, así que no es comparable en valor absoluto con el del router.
- `eval_router.py --mode answer_only` genera directo (`Router.run_direct`, greedy) y puntúa la salida como `<|answer|> T` contra la respuesta esperada con `verify.ts`. En unknown/imposibles toda respuesta es alucinación (`abstain_correct` = 0). `acc_action`, `ece_*`, `invalid_scripts`, `search_recall` y `per_action` quedan en `null` (no hay acciones ni confianza); `compare.py` los muestra como `-`.
- `eval.json` lleva `mode` (`router` | `answer_only`; los previos sin campo se tratan como `router`). `compare.py` acepta rutas o run-ids y 2 o más evaluaciones.

### Runtime

`python runtime.py --ckpt <best.pt> "pregunta"` imprime el ciclo completo. La primera posición se limita a las 4 acciones y los tokens especiales (salvo `<|end|>`) quedan prohibidos en el texto. `execute` se decodifica con gramática (prefijos válidos de JavaScript vía `@babel/parser`, `--no-grammar` para desactivarla) y se valida además contra `client.d.ts` antes de correrlo en QuickJS (`data-gen/exec-cli.ts`); un script inválido no se ejecuta: el runtime se abstiene y lo cuenta en `invalid_scripts`. El KV cache está activo por defecto (`GPT.forward_cached`; `--no-kv-cache` para comparar). Greedy.

`search` usa BM25 sobre `graph.json` por defecto o WeGraph real con `--retrieval wegraph` (`WEGRAPH_URL` + `WEGRAPH_TOKEN`, o `--wegraph-url`/`--wegraph-token`; `/mcp` con `search_graph` + `get_node`). El gate de entidad se evalúa siempre: si el top-1 no nombra la entidad o no hay tarjetas, el resultado inyectado es `not_found` y el modelo elige la siguiente acción (aprendido: `abstain`); `--search-check` conserva el atajo legacy de abstenerse en el runtime.

### Inferencia restringida (sin reentrenar)

Flags opcionales, en `runtime.py` y `eval_router.py`; apagados, el comportamiento es el del modelo.

- `--copy-constraint`: máscara sobre el tokenizer GPT-2 (a nivel de bytes, maneja tokens que cruzan la comilla de cierre). En `execute`, el contenido de un string `"..."` tiene que ser un span del prompt que empiece y termine en límite de palabra, y un número tiene que aparecer en el prompt (constantes 0-10 siempre permitidas). En `search`, cada palabra de la consulta es del prompt o del vocabulario de relaciones (sacado de los search de train). Si el modelo quiere un token prohibido, el greedy cae en el mejor permitido.
- `--search-check`: tras BM25, si el top-1 no nombra la entidad de la consulta (sin acentos ni mayúsculas) el runtime devuelve `<|result|>not_found` y se abstiene inmediatamente. `res` lleva `not_found` y `final_action`; `eval.json` puntúa `<|abstain|>` y cuenta `not_found`.
- `eval_router.py --out <archivo>` evita pisar `eval.json`; `--variant` queda registrado (`base`, `copy`, `check`, `copy+check`) y `compare.py` lo muestra en el encabezado.
- No toca la política: `acc_action` no cambia. No hay `--force-execute-arith`.

```powershell
train/.venv/Scripts/python.exe train/eval_router.py --ckpt runs/router-125m-v1/ckpt/best.pt --copy-constraint --search-check --out runs/router-125m-v1/variants/eval-both.json
```

### Ablaciones y baseline d1 (fase 6, #33/#34)

- `answer_only + abstain`: `sft.py --mode answer_abstain` entrena con el dataset completo, mismo batch/lr/pasos/mezcla que el router; `to_no_tools` pasa todo ejemplo con respuesta a `answer` (los hechos `held_out` van al corpus) y deja `abstain`. Calibrar con `calibrate.py --mode answer_abstain --val <val.jsonl>` y evaluar con `eval_router.py --mode answer_abstain --test <test.jsonl> --graph <graph.json>`; el test se transforma igual y se compara contra la misma respuesta esperada.
- `router` sin grafo: `eval_router.py --without-graph ...` excluye `search` del ruteo (queda registrado en `eval.json` como `without_graph` y variante `nograph`); el grafo de verificación no cambia.
- d1-Omni, d1.2 y OpenCode decision models: `train/eval_d1.py` manda una pregunta `choice` de 4 acciones por ejemplo al endpoint System One. Local: `llama-server -m <gguf d1> -b 4096 -ub 4096`, después `--endpoint http://127.0.0.1:8080/v1/systemone`. Hosted Liquid: `--endpoint https://api.liquid.ai/decisions/v1/systemone --model d1.2 --api-key-env LIQUID_API_KEY`. OpenCode Go (`jev-1.16`, `gemini-decision-2`): `--endpoint https://opencode.ai/inference/go/systemone/v1/systemone --model jev-1.16 --auth-from-opencode` (usa la credencial OAuth activa de `opencode auth export`). Crudos en `runs/eval-d1/`.
- Bitácora de cada run (mejora + comparación): [docs/runs.md](../docs/runs.md).

### Fase 6 (#28, #29, #32, #35)

- `train/.venv/Scripts/python.exe train/build_augment.py` arma `data-gen/out-v2/augment-{train,val}.jsonl` (940/220 ejemplos naturales) sin tocar el eval externo.
- `sft.py --extra-data ../data-gen/out-v2/augment-train.jsonl ...` entrena `router-125m-v2-ext` desde `router-125m-v2-copy` (config completa en [docs/results-2026-12-29-fase6.md](../docs/results-2026-12-29-fase6.md)).
- `calibrate.py --val val.jsonl --val augment-val.jsonl` ajusta T con formatos externos en dev (`--val` repetible).
- `calibrate_result.py --ckpt ... --val val.jsonl --val augment-val.jsonl` escribe `result_calibration.json`; `eval_router.py` lo carga solo y agrega `ece_result` (features `conf` + `not_found`).
- `serve_openai.py --ckpt <run>/ckpt/best.pt --graph data-gen/out-v2/graph.json --port 8787` expone el router; en el repo de WeGraph: `RESPONDER=local RESPONDER_MODEL=<run> LOCAL_BASE_URL=http://127.0.0.1:8787/v1 bun run eval`.

### Tests (CPU, modelo diminuto: 2 capas, d=128)

```powershell
train/.venv/Scripts/python.exe train/tests/run_all.py          # todos
train/.venv/Scripts/python.exe train/tests/test_sft.py         # formato, 20 pasos de SFT, el loss baja
train/.venv/Scripts/python.exe train/tests/test_calibrate.py   # temperatura + ECE
train/.venv/Scripts/python.exe train/tests/test_runtime.py     # ciclos execute y search de punta a punta
train/.venv/Scripts/python.exe train/tests/test_copy_constraint.py # máscaras de copia y search-check
train/.venv/Scripts/python.exe train/tests/test_eval_router.py # genera eval.json (router y answer_only)
train/.venv/Scripts/python.exe train/tests/test_compare.py     # tabla compare.py con dos eval.json falsos
train/.venv/Scripts/python.exe train/tests/test_wegraph.py     # cliente MCP WeGraph y retriever (servidor fake local)
train/.venv/Scripts/python.exe train/tests/test_kv_cache.py    # equivalencia y latencia del KV cache
train/.venv/Scripts/python.exe train/tests/test_grammar.py     # gramática de execute (oráculo Babel) y combinación con copia
train/.venv/Scripts/python.exe train/tests/test_result_cal.py  # calibración de confianza del resultado
train/.venv/Scripts/python.exe train/tests/test_serve_openai.py # servidor OpenAI-compatible mínimo
train/.venv/Scripts/python.exe train/tests/test_audit_trace.py  # trazas de auditoria y logit lens
```

Audit traces are off by default. Enable them with `--audit-trace PATH` on `eval_router.py`, `hive_v3_eval.py`, `hive_h1_eval.py`, or `runtime.py`. Add `--audit-lens` for the optional logit-lens dump. Pretty-print with `train/.venv/Scripts/python.exe train/audit_print.py TRACE.jsonl`. Example dumps and overhead: `train/hive_audit.py`. Schema and the J-lens limit: `docs/hive-audit-trace.md`. Measured identity and overhead: `docs/results-2026-12-31-hive-audit-trace.md`.

P2 hybrid routing: `train/.venv/Scripts/python.exe train/hive_hybrid_eval.py --device cuda --audit-trace --audit-lens`. Rules, learned 4-class head, and hybrid fallback live in `train/hybrid_router.py`. Fresh frozen set: `data-gen/hive-hybrid-route/`. Trace dumps stay in `runs/hive-hybrid-router/traces/`. Aggregated failure analysis: `train/hive_hybrid_analyze.py`. Results: `docs/results-2026-12-31-hive-hybrid-router.md`.

`test_sft.py` también corre 20 pasos de `--mode answer_only` y `--mode answer_abstain`, y verifica el formato de copia (`--copy-weight`) y `not_found`. `test_runtime.py` prueba el gate `not_found` con y sin `--search-check`.

Fuerzan CPU (`CUDA_VISIBLE_DEVICES=""`) y escriben en un directorio temporal (`CORTEX_RUNS_DIR`), nunca en `runs/`. `test_runtime.py` usa un modelo stub que emite una traza fija para probar el loop sin un modelo entrenado.

### Supervisor (auto-resume)

El 2026-11-17 el run murió en el paso 5213 sin traceback: un reset del driver NVIDIA (`nvlddmkm`, evento 153 en el log System) mató el contexto CUDA. `train/supervise.ps1` corre `train.py` y, si sale con código distinto de 0, espera 30 s y retoma con `--resume` (hasta 10 veces). Registra cada intento en `runs/<id>/supervise.log` y la salida en `runs/<id>/train.<n>.log`.

```powershell
Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$PWD\train\supervise.ps1",'-RunId','base-125m-v1','-Config','configs\base-125m-full.json'
```

Parar: matar el proceso `powershell` del supervisor y su `python` hijo (`taskkill /PID <pid-supervisor> /T /F`).

## Experimento de referencias (reglas inventadas)

Descripción y criterios: `docs/experiments/referencias.md`. Datos: `bun run datagen:rules` (-> `data-gen/out-rules/`).

- Formato encadenado (`sft_format.py`): `P <|search|> Q <|end|> <|result|> tarjetas <|execute|> script <|end|> <|result|> R <|answer|> A <|end|>`. Sin loss en los `<|result|>`.
- `runtime.Router` hace hasta `max_calls=3` llamadas; con `--copy-constraint` el script copia de prompt + resultados previos (la tarjeta).
- `eval_router.py --graph data-gen/out-rules/graph-eval.json`: en la familia `reglas` puntúa el último `execute` y clasifica el error (`signatures.py`).
- `sft.py` guarda `step-<N>.pt` cada `--ckpt-interval` (trayectoria).
- Corrida completa (GPU): `bash run_rules.sh` (log en `../runs/rules.log`). Tests: `tests/test_chain.py`.
