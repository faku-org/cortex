# Resultados fase 4 y 5 (2026-12-29)

Cierre de #21–#27 en la rama `feat/fase-4-5`. Los números de abajo son salidas reales de los tests y evals; los JSON quedan en `runs/router-125m-v2-copy/` (no versionado).

## #21 Sandbox QuickJS real

`data-gen/sandbox.ts` usa `@wefaber/codemode-sandbox-quickjs@0.4.1`: `runScript` (no confiable) corre en un Worker con QuickJS y `runScriptTrusted` (scripts del generador) en proceso. Se eliminaron `sandbox-core.ts` y `sandbox-worker.ts`.

- `bun test data-gen`: **33 pass, 0 fail**, 3 archivos, 37 186 expect(), 6.81 s.
- Scripts inválidos y límites de tiempo siguen sin ejecutarse (`wegraph.test.ts`, `sandbox` en `data-gen`).

## #22 Recuperación WeGraph en vivo

`train/wegraph.py` habla JSON-RPC con `/mcp` del nodo real (`search_graph`, `get_node`) y `--retrieval wegraph` en runtime y eval usa ese retriever. `WEGRAPH_URL` / `WEGRAPH_TOKEN` salen del entorno (o flags). `data-gen/fixtures/graph.json` queda como fixture para tests.

- Prueba en vivo: `search_graph("style palette eternity", 3)` → matched 9, 3 tarjetas, snapshot 103 (`style.eternum.palette`, `err.break-tokens`, `style.eternum.reject-gradient`); `get_node` devuelve el nodo.
- El nodo de producción rechaza `/codemode/execute` con bearer directo: `HOST_ERROR: This node runs one operation per request: send programs to the WeFaber gateway`. Por eso el retrieval usa MCP y las trazas `wegraph` usan un host sintético.
- `test_wegraph.py` pasa; test de integración con servidor MCP local.

## #23 Trazas WeGraph en Code Mode

Nueva familia `wegraph` en `data-gen` con 5 subtipos: `tag_ids`, `search_count`, `node_content`, `propose_add`, `confirm_write`. El host sintético (`data-gen/wegraph.ts`) tiene snapshots append-only, `candidates`, `audit`, reloj e IDs deterministas; `verify.ts` clona el mundo antes de correr el script.

- Verificado en `bun test data-gen` (incluye `wegraph.test.ts`): determinismo, validez, sin leaks train/val/test.
- `data-gen/README.md` describe la familia.

## #24 Escritura `propose_update` / `confirm_update`

- Host: `codemode.wegraph.proposals.update` encola un candidato sin tocar el grafo; `proposals.confirm` con `accepted: true` appendea el snapshot y deja entrada en `audit`; `accepted: false` solo audita el rechazo.
- Runtime: `Router(memory=WgState)` pasa el estado al script (`exec-cli.ts`), devuelve `wegraph` actualizado y lo aplica in place. `--memory`/fixture en tests.
- Tests: `wegraph.test.ts` y `test_runtime.py` (llamada por tool, confirmación explícita, auditoría).

## #25 KV cache en el runtime

`Block.forward(x, past=None, return_past=False)` y `GPT.forward_cached(idx, past=None)`; `Router` usa `kv_cache=True` por defecto y acepta `--no-kv-cache`. Prefillea la ventana y re-prefillea al desbordar `block_size`.

- `test_kv_cache.py` pasa (mismos tokens con y sin cache).
- Medición CPU diminuta (80 tokens): sin cache **744 ms (107.5 tok/s)**, con cache **286 ms (279.7 tok/s)** → **2,6×**.

## #26 Gramática completa para `execute` durante la decodificación

`train/grammar.py` pide la máscara de tokens válidos a un oráculo Babel persistente (`train/grammar-oracle.ts`, `@babel/parser`): tokens puros filtrados por clase precalculada, ambiguos validados contra el parser con caché, `<|end|>` solo cuando el prefijo ya parsea completo. Se combina con `ScriptCopy` (`combine`).

- `test_grammar.py` pasa: scripts del dataset permitidos token a token, prefijos inválidos (`const x =`, string sin cerrar, operador colgando) rechazados, END solo al completar, y `copy + gramática` juntos.
- Prueba manual sobre 20 scripts del test: 908 pasos, 0 tokens rechazados, 18.72 s, 274 entradas de caché.
- Externo con el modelo nuevo: `invalid_scripts` 34 (base v2 sin gramática) → **4** con gramática (5 con `--no-grammar`). En sintético: 9/600 (3.0% de las respuestas; 300 scripts execute) vs 5% v1 en 2026-11-17; los 9 restantes son 2 BigInt literales del copy, 3 IDs fuera de `client.d.ts` y 4 bucles que agotan el presupuesto de 320 tokens.

## #27 Copia de literales + `not_found` entrenados

Cambios:

- `sft_format.py`: `Sample.copy` marca tokens de literales copiables (strings/números del prompt en `execute`, términos de la consulta en `search`, y `execute` encadenado con prompt + resultado); `to_xy(copy_weight)` multiplica el peso de loss en esos tokens; `build_not_found_sample` construye `search → not_found → abstain` desde ejemplos `unknown`.
- `sft.py`: `--copy-weight` (default 1.0), `--not-found-frac` (default 0.0, solo router), guardados en config/resume; `collate` aplica el peso.
- `runtime.py`: el gate `nf` se calcula siempre en el primer `search` (sin tarjetas / score bajo / entidad fuera de top1); sin `--search-check` inyecta `not_found` y `_next_action` elige entre `abstain` / `execute` / `answer` aprendido del SFT. Con `--search-check` queda el comportamiento legado.

Run `router-125m-v2-copy`: init `runs/base-125m-v2/ckpt/best.pt`, `data-gen/out-v2` (4000/600/600), 3000 pasos, batch 16×2, lr 1e-4, mix `sft=0.6,corpus=0.25,stories=0.15`, `--compile --copy-weight 2.0 --not-found-frac 0.05` (200 muestras `not_found`). Val loss 0.3512, acc_action 0.850.

Calibración (`out-v2/val.jsonl`, 600): T = **2.3955**, ECE 0.0997 → **0.0749**, NLL 0.5168 → 0.3479.

Eval sintético (`data-gen/out-v2/test.jsonl`, 600, sin flags; gramática y KV cache por defecto):

| métrica             | router v2  | router v2 copy+not_found |
| ------------------- | ---------- | ------------------------ |
| exactitud           | 56.5%      | **60.0%**                |
| abstention correcta | 89.4%      | **93.3%**                |
| alucinaciones       | 65 (10.8%) | **52 (8.7%)**            |
| search recall       | 34.4%      | **48.8%**                |
| `not_found`         | 0          | 67                       |
| scripts inválidos   | 8          | 9                        |
| acción correcta     | 86.7%      | 85.3%                    |
| segundos            | 220.6      | 398.4                    |

Eval externa (`data-gen/external/examples.jsonl`, 386, **sin** `--copy-constraint` ni `--search-check`):

| métrica                       | base v2    | copy+not_found |
| ----------------------------- | ---------- | -------------- |
| exactitud                     | 25.4%      | **30.3%**      |
| acción correcta               | 32.4%      | **39.4%**      |
| scripts inválidos             | 34         | **4**          |
| abstención familia abstention | 80.8%      | **95.8%**      |
| alucinaciones                 | 65 (16.8%) | **43 (11.1%)** |
| `not_found`                   | 0          | 129            |
| PopQA exactitud               | 0.8%       | **1.7%**       |
| GSM8K exactitud               | 0.0%       | 0.0%           |

Sin gramática en externo: exactitud 30.3%, acción 39.4%, inválidos 5. El resto de la mejora viene del SFT de copia y `not_found`, no de flags.

## Reproducir

```bash
bun test data-gen
train/.venv/Scripts/python.exe train/tests/run_all.py

# calibración + eval sintético (sin flags)
cd train
PYTHONPATH=. .venv/Scripts/python.exe calibrate.py --ckpt ../runs/router-125m-v2-copy/ckpt/best.pt --val ../data-gen/out-v2/val.jsonl
PYTHONPATH=. .venv/Scripts/python.exe eval_router.py --ckpt ../runs/router-125m-v2-copy/ckpt/best.pt --test ../data-gen/out-v2/test.jsonl --graph ../data-gen/out-v2/graph.json --out ../runs/router-125m-v2-copy/eval.json
PYTHONPATH=. .venv/Scripts/python.exe eval_router.py --ckpt ../runs/router-125m-v2-copy/ckpt/best.pt --test ../data-gen/external/examples.jsonl --graph ../data-gen/external/graph.json --out ../runs/router-125m-v2-copy/external/eval-base.json --variant external-base
```

Retrieval vivo: `WEGRAPH_URL=... WEGRAPH_TOKEN=...` y `--retrieval wegraph` (runtime o `eval_router.py`).
