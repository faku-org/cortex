# cortex

Investigación: un modelo chico (~125M–300M) que razona en sus pesos y guarda el conocimiento afuera. Un router de acciones calibrado decide si responder, consultar la memoria (WeGraph), ejecutar código (Code Mode) o abstenerse.

Estado: `v0.11.1`. Bases de 124M v1 y v2 entrenadas; router v2 (copy + ext) evaluado en sintético y en externo; experimento Hive H1 (adapters modulares vs fine-tune monolítico + router de dominio). Resultados en [results-2026-12-30-hive-h1.md](results-2026-12-30-hive-h1.md).

## Hipótesis

1. Si el conocimiento vive en un grafo externo y no en los pesos, un modelo de 125M–300M puede igualar a uno mucho más grande en tareas que dependen de hechos (antecedente: RETRO).
2. Un router de varias clases, calibrado (`answer` / `search` / `execute` / `abstain`), reduce las alucinaciones frente a un modelo que siempre responde.
3. La decodificación restringida contra `client.d.ts` de Code Mode permite que un modelo chico use tools sin generar llamadas inválidas.

## Diseño

| Pieza                | Qué es                                                                                                                                          | Origen                                                       |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `train/`             | Entrenamiento en PyTorch (venv con Python 3.12)                                                                                                 | nuevo                                                        |
| `ui/`                | UI de debugging: loss, VRAM, tokens/s, calibración, abstención vs precisión, comparación de runs                                                | este repo (Vite + `@wefaber/ui` + `@wefaber/tokens`)         |
| Memoria              | Grafo tipado append-only; escribe con `propose_update` / `confirm_update`                                                                       | `WeFaber/herramientas/wegraph-work`                          |
| Tools                | `search` + `execute` sobre una API tipada en sandbox QuickJS                                                                                    | `WeFaber/herramientas/codemode`                              |
| Embeddings           | EmbeddingGemma 300M local (`llama-server`, puerto 8891), cliente `@wefaber/embed`                                                               | igual que `Astra/astra-dev` (`scripts/dev/plan.ts`)          |
| Maestro / línea base | d1.2 (API de Liquid, el más nuevo y mejor calibrado) como maestro; d1-Omni (2B y 600M, GGUF local, generación anterior) como línea base offline | API `decisions/v1/systemone`; `E:/Proyectos/_scratch/models` |

### Router de acciones

Usa el mismo contrato tipado que Clef y d1 (`noul` / `choice` / `score`): cada acción tiene su probabilidad y existe un `not_found` explícito.

| Acción    | Qué hace                                               |
| --------- | ------------------------------------------------------ |
| `answer`  | Responde con lo que tiene en los pesos                 |
| `search`  | Explora la spec y el grafo (barato, devuelve tarjetas) |
| `execute` | Escribe un script restringido por `client.d.ts`        |
| `abstain` | "No sé" calibrado                                      |

### Logging

El entrenador escribe `runs/<id>/metrics.jsonl` en cada paso. Un servidor Bun lo lee y lo emite por SSE a la UI. El entrenador no tiene servidor propio.

Vista **Entrenamiento** (`#/`, la que abre): el orbe de cortex.wefaber.net con lo que aprendió el modelo adentro. Abre en el run más nuevo.

| Escena   | Ruta                  | Qué muestra                                                                                      |
| -------- | --------------------- | ------------------------------------------------------------------------------------------------ |
| Inicio   | `#/run/<id>`          | Si entrena, cuánto falta, mejor loss y cantidad de mejoras                                       |
| Curva    | `#/run/<id>/curva`    | Loss, perplejidad, aprendizaje y velocidad; el deslizador vuelve atrás y el orbe también         |
| Mejoras  | `#/run/<id>/mejoras`  | Las últimas validaciones que superaron a todas las anteriores                                    |
| Comparar | `#/run/<id>/comparar` | Contra otro run entrenado con los mismos textos, o contra `base-125m-v1` (números del documento) |
| Máquina  | `#/run/<id>/maquina`  | Placa en vivo (`/api/gpu`, con `nvidia-smi`), tokens, tiempo y cortes                            |

Dentro del orbe hay una nube: un centro unido a la pared por nueve conexiones, como las de las neuronas (contacto ancho y suave, puente fino). Crece con lo que aprendió el modelo. Mientras entrena, cada paso manda una señal por todas y una mejora las enciende juntas; si el entrenador se frena, se quedan quietas. En Inicio el orbe se ve entero mientras entrena. El color va de violeta gris a verde según cuánto bajó la loss. Para probarla sin entrenar: `bun run fake-run`. Cómo está hecho: [src/orb/README.md](../src/orb/README.md).

Vista **Orbe** (`#/orb`): baja el orbe como PNG para la marca, de 512 a 4096 px, con fondo transparente o liso, de día o de noche, con o sin la nube. El sistema de diseño de Cortex (colores, letras, nombre, orbes) está en [un artifact de Claude](https://claude.ai/artifact/E6KwKiXU2Jb5bcSE3nhLSQ), privado de Faku.

Vista **En vivo** (`#/live`): el server lanza `train/live.py` (un proceso, modelo cargado en GPU, pedidos en cola) y reenvía por SSE cada paso del loop del router (`Router.on_event`): decisión con sus probabilidades, búsqueda con tarjetas y puntajes, script, validación, ejecución y respuesta. Pensada para entender qué hace el modelo sin leer los JSON de eval.

## Hardware

RTX 5070 (12 GB), Ryzen 7 5700X, 32 GB RAM. Desde cero con bf16 y AdamW, el techo práctico es ~500M parámetros con gradient checkpointing.

## Fases

- [x] 1. Venv de Python 3.12 + PyTorch con CUDA; verificar que la GPU funciona. (torch 2.13.0+cu130, RTX 5070 sm_120, matmul bf16 OK)
- [x] 2. Línea base de 124M: TinyStories completo (474M tokens, 28 930 pasos), mejor val loss 1.32 (ppl 3.75). Checkpoints, resume y supervisor con auto-resume. Pendiente menor: medir grad checkpointing.
- [x] 3. UI mínima con curvas de loss en vivo. Server SSE + UI (lista, detalle, comparación); verificada por Faku en el browser.
- [x] 4. Trazas sintéticas verificables (`data-gen/`, 4 familias + `wegraph`, verificador exacto, splits sin fuga). Hecho: sandbox QuickJS real (`@wefaber/codemode-sandbox-quickjs`), trazas de WeGraph en Code Mode con host sintético (`codemode.wegraph.*`), `search` con recuperación WeGraph real por MCP (`--retrieval wegraph`), escrituras `propose_update` / `confirm_update` auditables en el runtime y el host.
- [x] 5. Router de acciones + tokens de acción + decodificación restringida. Código y tests en CPU OK (`train/{sft,router,calibrate,runtime,eval_router}.py`). SFT real v2 (`router-125m-v2`) y SFT con copia de literales + `not_found` (`router-125m-v2-copy`); gramática completa de `execute` durante la decodificación (oráculo Babel, `grammar.py`); KV cache en el runtime (`--no-kv-cache` para comparar).
- [x] 6. Evaluación: línea base vs router vs d1-Omni (aciertos, abstenciones correctas, alucinaciones, uso de memoria); integrar como `RESPONDER=local` en el evaluador de WeGraph. Hecho: router vs `answer_only`, ablaciones (`answer_only`+abstain, router sin grafo), baseline d1-Omni, `RESPONDER=local` con `train/serve_openai.py` (corre de punta a punta con `router-125m-v2-ext`), generalización externa con formatos naturales en SFT/dev (acción externa 39.4% → 69.4%, ECE acción 0.209 → 0.116) y calibración de resultado (ECE 0.475 → 0.028 sintético / 0.274 externo). Falta: `d1.2` (bloqueado por `LIQUID_API_KEY`).

## Dependencias abiertas

- WeGraph en Code Mode: el nodo de producción expone `/mcp` (`search_graph`, `get_node`) y rechaza `/codemode/execute` con bearer directo (`HOST_ERROR: one operation per request`). El retrieval en vivo usa MCP; las trazas `wegraph` usan un host sintético con la forma de `codemode.wegraph.*`.

## Documentos

- [runs.md](runs.md): bitácora de runs (qué cambió, métricas y comparación).
- [results-2026-12-30-hive-h1.md](results-2026-12-30-hive-h1.md): H1 modular adapters vs monolithic fine-tune and domain router results (#38).
- [hive-h1-results/](hive-h1-results/README.md): JSON outputs, summaries and per-seed evals behind the Hive H1 results.
- [results-2026-12-29-ablaciones.md](results-2026-12-29-ablaciones.md): ablaciones `answer_only + abstain` y router sin grafo (#33), baseline d1-Omni (#34).
- [fixes-2026-12-29-v0.9.0/README.md](fixes-2026-12-29-v0.9.0/README.md): brechas abiertas de Cortex (herramientas, router, experimentos, escala).
- [fixes-2026-12-27-v0.8.0/README.md](fixes-2026-12-27-v0.8.0/README.md): el orbe para la marca y su issue.
- [fixes-2026-12-27-v0.7.0/README.md](fixes-2026-12-27-v0.7.0/README.md): pedidos de Faku del 27/12 y su issue.
- [results-2026-12-27.md](results-2026-12-27.md): base v2, SFT router v2 (sintético + control externo), benchmark de `torch.compile`.
- [results-2026-12-29-fase4-5.md](results-2026-12-29-fase4-5.md): QuickJS, WeGraph (retrieval, trazas, escrituras), KV cache, gramática de `execute`, copia + `not_found` entrenados (#21–#27).
- [results-2026-12-29-fase6.md](results-2026-12-29-fase6.md): generalización externa, calibración externa, confianza del resultado y WeGraph `RESPONDER=local` (#28, #29, #32, #35).
- [hive-v3-plan.md](hive-v3-plan.md): plan de ejecución de Hive v3 y decisiones propuestas (#37–#41).
- [results-2026-11-17.md](results-2026-11-17.md): primera comparación router vs línea base, lectura y próximos pasos.
- [hive-v3.md](hive-v3.md): diseño de Hive v3 (router central, módulos de dominio, contratos, nodos, tokenizer y looped transformers).
- [hive-3.1-research-plan.md](hive-3.1-research-plan.md): Hive 3.1 research plan, hypotheses, and phases P0-P7.
- [hive-audit-trace.md](hive-audit-trace.md): per-query JSONL audit traces and optional logit-lens dumps.
- [results-2026-12-31-hive-audit-trace.md](results-2026-12-31-hive-audit-trace.md): P1 identity, overhead, and example-trace readings. Traces are a developer analysis tool.
- [results-2026-12-31-hive-hybrid-router.md](results-2026-12-31-hive-hybrid-router.md): P2 hybrid router, fresh routing set, calibration, and end-to-end numbers.
- [applications/README.md](applications/README.md): borradores para pedir cómputo (TRC, Nebius, CloudRift, Anthropic). No enviados.

- [experiments/referencias.md](experiments/referencias.md): aprender mediante referencias (reglas inventadas, pesos vs grafo).
- [experiments/referencias-resultados.md](experiments/referencias-resultados.md): resultados v1 (referencia generaliza y abstiene; pesos inventa).
- [experiments/looped-probe.md](experiments/looped-probe.md): looped transformer vs estándar en pointer-chasing + verificación del paper Looped Weight-Space Programming.
