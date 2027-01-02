# Bitácora de runs

Cada run de `runs/` (no versionado) queda anotado acá con qué cambió, su métrica clave y contra qué se compara. Los crudos están en `runs/<id>/config.json`, `metrics.jsonl`, `eval.json` y `variants/`.

## Tabla rápida

| Run                                                             | Fecha      | Mejora / qué prueba                                                                                                                                 | Resultado clave                                                                                                                    | Comparación                                                                                                                                                         |
| --------------------------------------------------------------- | ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `base-125m-v1`                                                  | 2026-11-17 | Base TinyStories 124M (1 epoch)                                                                                                                     | val loss 1.32 (ppl 3.75)                                                                                                           | punto de partida                                                                                                                                                    |
| `router-125m-v1`                                                | 2026-11-17 | Primer router SFT (1500 pasos)                                                                                                                      | acc 41.9%, acción 86.9%, aluc. 23.1%                                                                                               | vs `answer-125m-v1` 3.1% / 96.9%                                                                                                                                    |
| `base-125m-v2`                                                  | 2026-12-26 | Base v2: validación fija, eager                                                                                                                     | val loss 1.4401 (ppl 4.22)                                                                                                         | no comparable 1:1 con v1 (ventanas distintas)                                                                                                                       |
| `router-125m-v2`                                                | 2026-12-27 | Datos v2 + `compile=true`, 3000 pasos                                                                                                               | copy-check acc 76.3%, acción 86.7%, aluc. 8.8%                                                                                     | v1: 41.9% → 76.3% acc; externo 28.0%                                                                                                                                |
| `hive-math-v0`                                                  | 2026-12-27 | Primer adapter LoRA de dominio (Matemática)                                                                                                         | best val 5.84 (step 800), 167.9 s                                                                                                  | sin eval de dominio todavía                                                                                                                                         |
| `answer-abstain-125m-v2`                                        | 2026-12-29 | Ablación #33: sin tools/grafo, con abstención                                                                                                       | acc 28.8%, acción 93.0% (2 clases), aluc. 68.2%                                                                                    | vs `answer-125m-v1` 3.1% / 96.9%; router v2 76.3% / 8.8%                                                                                                            |
| `router-125m-v2` sin grafo                                      | 2026-12-29 | Ablación #33: `search` excluido del ruteo                                                                                                           | acc 55.7%, aluc. 18.2% (109)                                                                                                       | vs base 56.5% / 10.8%: suben las alucinaciones                                                                                                                      |
| `eval-d1/d1-omni-600M`                                          | 2026-12-29 | Baseline #34 zero-shot (llama.cpp Q8, CPU)                                                                                                          | acción 45.5%, ECE 0.208                                                                                                            | router v2: 86.7% / 0.061                                                                                                                                            |
| `eval-d1/d1-Omni-2B`                                            | 2026-12-29 | Baseline #34 zero-shot (llama.cpp Q4_K_M, GPU)                                                                                                      | acción 54.0%, ECE 0.169                                                                                                            | router v2: 86.7% / 0.061                                                                                                                                            |
| `eval-d1/jev-1.16`                                              | 2026-12-29 | Decision model OpenCode Go (zero-shot)                                                                                                              | acción 76.5%, ECE 0.068                                                                                                            | d1-Omni-2B 54.0% / 0.169; router v2 86.7% / 0.061                                                                                                                   |
| `eval-d1/gemini-decision-2`                                     | 2026-12-29 | Decision model OpenCode Go (zero-shot)                                                                                                              | acción 78.8%, ECE 0.080                                                                                                            | jev-1.16 76.5% / 0.068; router v2 86.7% / 0.061                                                                                                                     |
| `eval-d1/d1.2`                                                  | —          | Maestro hosted Liquid API                                                                                                                           | pendiente de `LIQUID_API_KEY`                                                                                                      | —                                                                                                                                                                   |
| `looped-probe`                                                  | 2026-12-29 | #36: tarea corregida, 20k × 3 seeds                                                                                                                 | los 4 modelos ≈ azar (0.26)                                                                                                        | 8k corregida: igual; corrida 1: empate a igual cómputo                                                                                                              |
| `lora-sanity-c4-lr1e-3-s0` (+ `lora-sanity-c4-lr5e-5-s0`)       | 2026-12-31 | Sanity LoRA rank 32: identidad, gradientes y merge OK; overfit de 1 ejemplo de teoría                                                               | exact 0/1, token loss 1.1392 (lr 1e-3) y 1.1420 (lr 5e-5), 500 pasos legacy sin compile                                            | D4 0/24 reproducido exacto; causa medida: filas wte/head congeladas casi clon (cos hasta 1.000000) en 4 tokens                                                      |
| `lora-sanity-c4sel-lr1e-3-s0` (+ `lora-sanity-c4sel-lr5e-5-s0`) | 2026-12-31 | Mismo overfit de 1 ejemplo con filas wte/head selectivas entrenables (24 filas, theory-targets)                                                     | exact 1/1, token loss 0.000060 (lr 1e-3) y 0.000137 (lr 5e-5) en el paso 500, legacy sin compile                                   | vs `lora-sanity-c4-*` sin filas selectivas (0/1, loss 1.14): la tabla congelada era el cuello de botella; check 3b in-memory vs recarga por ambos loaders: diff 0.0 |
| `lora-sanity-c5sel-lr1e-3-s0` (+ evals Phase 2 sin run id)      | 2026-12-31 | Check 5 selectivo con 24 ejemplos de teoría; Phase 2 copy-constraint en aritmética route-b y v2                                                     | c5 final: train exact 24/24, token loss 0.032218, val 4/24; route-b copy 0/102 off y on; v2 copy 78/150 a 127/150, inválidos 2 a 0 | D4 0/24 y P2b 0/102 reproducidos en modo off; copy ayuda en v2 pero no en route-b (operando vacío en los 60 pares que difieren)                                     |
| `lora-sanity-phase2b` (evals sin run id, mismo branch)          | 2026-12-31 | Guard de operando numérico vacío en ScriptCopy + ejecutor marca literales numéricos vacíos como inválidos; re-eval route-b/v2 y parser determinista | route-b copy on 39/102 (antes 0/102), inválidos 0; v2 copy on 129/150; parser no-modelo 34/34 y 150/150                            | Phase 2 route-b 0/102 y v2 127/150; el guard elimina el cierre vacío y el ejecutor ya no ejecuta BigInt("") como 0                                                  |

## Detalle

### `base-125m-v2`

- 124.0M, TinyStories completo, 28.930 pasos × 16.384 tokens = 474M tokens; `micro_batch 8 × grad_accum 4`, lr 6e-4; ~2 h 36 min, `compile=false`.
- Validación determinística con ventanas fijas (`seed+1`, 20 batches). Mejor val loss 1.4401 en el paso 28.930.
- Contra `base-125m-v1`: v1 dio 1.32 pero con ventanas aleatorias distintas; no es comparación idéntica.

### `router-125m-v2`

- Init `base-125m-v2/ckpt/best.pt`; datos `data-gen/out-v2` (4000 train / 600 val / 600 test); 3000 pasos, batch 16 × 2, lr 1e-4, mix `sft=0.6, corpus=0.25, stories=0.15`, `compile=true`, 33.7 min, best val 0.3688 (step 2700), T=2.9428.
- Mejoras vs v1: aritmética fácil a `execute` con script, más plantillas en hechos/Code Mode/imposibles, validación fija, `torch.compile` (+19% tokens/s).
- Test sintético v2 (n=600): base 56.5% acc / 86.7% acción / 10.8% alucinaciones / ECE resultado 0.314; `copy+check` 76.3% acc / 86.7% acción / 8.8% alucinaciones / ECE acción 0.061 / ECE resultado 0.117 / 11 scripts inválidos.
- Aritmética por subtipo (n=75): fácil 0% en v1 → 60.0% base / 76.0% copy-check; difícil 41.3% → 92.0%.
- Control externo (n=386, GSM8K-es/PopQA/KUQ): base 25.4% acc / 32.4% acción / 16.8% alucinaciones; `copy+check` 28.0% / 32.4% / 14.8%.

### `hive-math-v0`

- Primer módulo de dominio con adapter LoRA (rank 8, alpha 16) sobre `base-125m-v2` congelada.
- Datos: 24 conceptos de teoría en español × 3 paráfrasis + aritmética `execute` de `data-gen/out-v2`; 1200 pasos, 167.9 s, best val 5.84 en paso 800 (`runs/hive-math-v0/adapter.json`).
- Todavía sin eval de dominio separada (teoría vs aritmética, retención de tools).

### `answer-abstain-125m-v2` (ablación #33)

- Mismo `base-125m-v2` y mismos 3000 pasos/batch/lr/mix/seed que `router-125m-v2`; modo `answer_abstain`: todo ejemplo con respuesta pasa a `answer` (hechos `held_out` al corpus LM), `abstain` queda; sin tools ni grafo.
- Primer intento con `torch.compile` cayó a 3–8k tok/s tras el paso ~450; se reanudó desde `last.pt` (paso 1000) con `--no-compile` a ~46k tok/s. Best val 2.780 en paso 1200; T=2.0246.
- Eval n=600: acc 28.8%, acción 93.0% (solo 2 clases), alucinaciones 68.2% (409), abstenciones correctas 86.7%, ECE acción 0.021, ECE resultado 0.642. Por familia: aritmética 1.3%, Code Mode 8.7%, hechos 5.3%, imposibles 100%.
- Comparación: `answer-125m-v1` (sin abstención) 3.1% acc / 96.9% alucinaciones; `router-125m-v2` copy-check 76.3% / 8.8%.
- Detalle en [results-2026-12-29-ablaciones.md](results-2026-12-29-ablaciones.md).

### `router-125m-v2` sin grafo (ablación #33)

- Mismo checkpoint `router-125m-v2`; `eval_router.py --without-graph` (variante `nograph`): `search` excluido del ruteo, decodificación base.
- Eval n=600: acc 55.7%, acción 85.8%, alucinaciones 18.2% (109), abstenciones correctas 91.1%, ECE acción 0.076, ECE resultado 0.377, scripts inválidos 6.
- Contra `router-125m-v2` base: acc 56.5% → 55.7% (−0.8 pp), alucinaciones 10.8% → 18.2% (+7.4 pp); hechos 13.3% → 10.0%. El grafo pesa más en alucinaciones que en exactitud en este test.

### `eval-d1` (baseline #34)

- `d1-omni-600M` (Q8_0, llama.cpp CPU) y `d1-Omni-2B` (Q4_K_M, llama.cpp GPU) zero-shot con la misma pregunta `choice` de 4 acciones, mismo test n=600. `train/eval_d1.py`; crudos `runs/eval-d1/`.
- `d1-omni-600M`: acción 45.5%, ECE 0.208; aritmética 48.0%, Code Mode 13.3%, hechos 38.7%, imposibles 82.0%.
- `d1-Omni-2B`: acción 54.0%, ECE 0.169; aritmética 83.3%, Code Mode 2.0%, hechos 30.7%, imposibles 100%.
- Referencia `router-125m-v2` copy-check: acción 86.7%, ECE 0.061.
- `jev-1.16` y `gemini-decision-2` (OpenCode Go, `inference/go/systemone/v1/systemone`, `--auth-from-opencode`, zero-shot): `jev-1.16` acción 76.5%, ECE 0.068; aritmética 100%, Code Mode 70.0%, hechos 36.7%, imposibles 99.3%. `gemini-decision-2` acción 78.8%, ECE 0.080; aritmética 100%, Code Mode 92.7%, hechos 22.7%, imposibles 100%. Ambos mejor que d1-Omni local y debajo del router v2 (86.7% / 0.061); ninguno elige `answer` (0/60). El Console endpoint de OpenCode dio 402 por balance vacío; `d1.2` de Liquid sigue pendiente de `LIQUID_API_KEY`.
- `d1.2` (Liquid API hosted): pendiente de `LIQUID_API_KEY`; el script ya acepta `--endpoint https://api.liquid.ai/decisions/v1/systemone --model d1.2`.

### `looped-probe`

- Pointer-chasing, 16 nodos, 12 aristas, k∈{1..4} train y k∈{1..8} eval; std2/std4 vs loop1x2/loop1x4.
- Corrida 1 (20k × 3 seeds, tarea con atajo): looped empató al estándar con ½–¼ de parámetros; no extrapoló; más loops en test rindió 0–0.5%.
- Corrida 2 (corrección del atajo, 8k × 1 seed): ningún modelo aprendió (k 1–4 ≈ 0.24–0.27, azar estructural 25%).
- Corrida 3 (#36): 20k × 3 seeds sobre la tarea corregida (`runs/looped-probe/corrected-20k-seed*.json`): std2/std4/loop1x2/loop1x4 quedan en 0.259–0.263 en k 1–4 y 0.248–0.252 en k 5–8 (azar estructural 25%, train loss ≈ ln 4); a 8 loops loop1x4 0.254, loop1x2 0.178. Ninguno aprende la tarea corregida incluso a 20k; no hay señal para preferir looped. Detalle en [experiments/looped-probe.md](experiments/looped-probe.md).

### `router-125m-v2-copy` (fase 4 y 5)

- Mismo init `base-125m-v2` y dataset `out-v2` que `router-125m-v2`, 3000 pasos, `--copy-weight 2.0 --not-found-frac 0.05` (200 muestras `not_found`); eval con gramática y KV cache por defecto.
- Calibración T=2.3955, ECE 0.0997 → 0.0749, acc_action 0.850.
- Sintético (600): exactitud 56.5% → 60.0%, abstención 89.4% → 93.3%, alucinaciones 10.8% → 8.7%, search recall 34.4% → 48.8%, `not_found` 67.
- Externo sin flags (386): exactitud 25.4% → 30.3%, acción 32.4% → 39.4%, inválidos 34 → 4, abstención 80.8% → 95.8%, alucinaciones 16.8% → 11.1%. Detalle en [results-2026-12-29-fase4-5.md](results-2026-12-29-fase4-5.md).

### `router-125m-v2-copy` (fase 4–5, #21–#27)

- SFT router desde `base-125m-v2` sobre `data-gen/out-v2` (3000 pasos, batch 16×2, lr 1e-4, mix `sft=0.6,corpus=0.25,stories=0.15`), `--copy-weight 2.0 --not-found-frac 0.05`; 200 muestras `not_found` sintéticas. Corrida: 14:31–14:46, val loss 0.3512, acc_action 0.850.
- Calibración: T=2.3955, ECE 0.0997 → 0.0749 (NLL 0.5168 → 0.3479).
- Sintético 600 (sin flags): exactitud 60.0%, abstención 93.3%, alucinaciones 8.7%, search recall 48.8%, `not_found` 67; base v2 56.5% / 89.4% / 10.8% / 34.4% / 0.
- Externo 386 (sin flags): exactitud 30.3% (base 25.4%), acción 39.4% (32.4%), scripts inválidos 4 (34), abstención 95.8% (80.8%), alucinaciones 11.1% (16.8%). Sin gramática: inválidos 5.
- Detalle: [results-2026-12-29-fase4-5.md](results-2026-12-29-fase4-5.md).

### `router-125m-v2-ext` (fase 6, #28/#29/#32)

- Fine-tune de `router-125m-v2-copy` con formatos naturales agregados (`augment-train.jsonl`: 940 ejemplos; total 4940), 2000 pasos, lr 5e-5, batch 16×2, `--copy-weight 2 --not-found-frac 0.05`. Mejor val loss 0.3373 (paso 1800), acc_action val 0.852–0.862.
- Calibración con val+augment-val (n=820): T=2.376, ECE dev 0.058 (solo val: T=2.739).
- Resultado calibrado (`result_calibration.json`, features `conf`+`not_found`): ECE resultado 0.028 sintético, 0.274 externo.
- Sintético 600: exactitud 62.8% (copy 60.0%), acción 85.7% (85.3%), alucinaciones 4.8% (8.7%), inválidos 5 (9).
- Externo 386: exactitud 30.1% (30.3%), acción 69.4% (39.4%), alucinaciones 3.6% (11.1%), ECE acción 0.116 (0.209). GSM8K acción 2.0% → 52.7%, PopQA 65.0% → 85.8%, KUQ unknown 59.2% → 73.3%.
- Evaluador de WeGraph con `RESPONDER=local` (servidor `train/serve_openai.py`): corre de punta a punta; métricas A/B en [results-2026-12-29-fase6.md](results-2026-12-29-fase6.md).
- Detalle: [results-2026-12-29-fase6.md](results-2026-12-29-fase6.md).

## Publicar un run (`ready`)

Cuando un run es el que tiene que mostrar el sitio, con los resultados ya escritos en `docs/results-<fecha>.md` y mergeados en `dev`:

```bash
bun scripts/ready.ts router-125m-v2 --results docs/results-2026-12-27.md
```

Pide `eval.json`, `variants/eval-copy.json`, `eval-check.json`, `eval-copy-check.json` y un run `answer_abstain` sobre el mismo test (`--baseline` si hay más de uno). Con `--dry-run` solo muestra las cifras. Si no, dispara `publish-run.yml` en `wefaber/cortex-site` con tu sesión de `gh` y marca `runs/<id>/category.json`. El sitio aplica las cifras, corre los checks, commitea y despliega; las mismas cifras dos veces no cambian nada.
