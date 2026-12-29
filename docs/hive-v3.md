# Hive v3 — diseño de arquitectura

Borrador de trabajo (2026-12-27). Extiende Cortex v2 (router de 4 acciones sobre una base de 124M) a un sistema de módulos de dominio coordinados por un router central. Nada de esto está implementado todavía: es el documento de diseño y el plan de experimentos para V3.

## Idea

**Hive = router central como _policy gateway_**. El router interpreta el pedido, elige a quién derivarlo, pide permiso a la política y puede denegar con motivo. Los módulos de dominio están aislados entre sí: no se conectan ni se llaman directamente; todo pasa por el router y queda auditado. Excepcionalmente el router puede abrir un **Nodo** (grupo de trabajo con contrato, presupuesto y alcance acotados) donde varios módulos comparten un espacio de trabajo y proponen al router.

Objetivos:

- **Escalabilidad**: agregar o actualizar un dominio (Biología, Ciencias Humanas, Matemática…) sin reentrenar el resto; fine-tuning específico por módulo.
- **Licenciamiento y borrado reales**: un laboratorio activa solo los módulos que le sirven; desactivar o borrar un módulo elimina sus pesos, su memoria y sus permisos.
- **Trazabilidad**: cada decisión del router (a quién llamó, a quién negó y por qué, con qué presupuesto) queda registrada.
- **Aprendizaje acotado**: la base común no contiene conocimiento privado de ningún dominio; el conocimiento vive en adapters y en la memoria externa.

## Tipos de componente

El diagrama conceptual mezcla componentes de distinta naturaleza; conviene separarlos desde el contrato:

| Componente                                             | Qué es                                                                                                                       | Dónde vive                |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| **Router**                                             | Modelo sobre la base común + cabeza/adaptador de ruteo. Emite acción, argumentos, confianza y motivo.                        | Núcleo                    |
| **Dominios** (Biología, Ciencias Humanas, Matemática…) | Adapter de dominio (LoRA/DoRA) + namespace de memoria + SFT de dominio y uso de tools.                                       | Módulo                    |
| **Memoria**                                            | Grafo tipado + búsqueda híbrida BM25/dense (`search`, `propose_update`/`confirm_update`). No es un modelo de dominio.        | Tool / módulo de servicio |
| **Personalidad**                                       | Capa compartida de estilo, tono y forma de ejecutar tareas (adapter o política compuesta). No es fuente de verdad.           | Capa transversal          |
| **Guardrails**                                         | Políticas determinísticas de permisos, contenido y presupuesto. Decide allow/deny con código y motivo.                       | Capa transversal          |
| **Aritmética y Código**                                | Módulo de Matemática con teoría + `execute` sandbox para el cálculo exacto. `execute` es una tool, no un modelo que calcula. | Dominio + tool            |
| **Nodos**                                              | Grupo temporal de módulos con contrato tipado, blackboard y permisos elevados explícitos.                                    | Orquestación              |

## Base común y módulos

- **Un tronco compartido** preentrenado, domain-neutral y sin align (estilo base LM). Si un dominio privado entra al pretraining, “borrar el módulo” no borra el conocimiento: los datos de dominio van solo a adapters, memoria y evals del módulo.
- **Módulos de dominio = adapters** sobre la misma base (LoRA/DoRA), no seis modelos desde cero. Ventajas: entrenamiento más barato con créditos AMD, activación/borrado por tenant, versionado por módulo y composición. Cada módulo tiene igualmente su SFT mínimo de formato y tools: un tronco crudo continúa texto, no responde pedidos.
- **Personalidad** se compone con el adapter del dominio al generar (estilo, cómo ejecuta) y se apoya en preferencias guardadas en la memoria del usuario. **Guardrails** no dependen del modelo: son reglas verificables antes y después de cada salida.
- **Router** vive sobre la misma base y tokenizer. Recibe el pedido, el estado de la conversación y el catálogo de módulos activos para el tenant; devuelve una acción (`responder`, `buscar`, `ejecutar`, `llamar_módulo`, `abrir_nodo`, `abstenerse`, `denegar`), argumentos tipados, confianza y motivo.
- **Denegar** requiere motivo estructurado (`not_enabled`, `no_capability`, `policy`, `budget`, `out_of_scope`…). La decisión de seguridad la toma la política determinística; el router la explica en lenguaje natural.
- **Aritmética**: el módulo aprende la teoría (conceptos, qué operación corresponde, cómo plantear un problema) y deriva el cálculo exacto a `execute`. Se evalúan por separado teoría y ejecución.

### Prototipo del adapter de Matemática (v0)

Código listo para correr cuando haya GPU/créditos; todavía sin métricas reales sobre la base de 124M (se agregan al correrlo):

- [train/adapter.py](../train/adapter.py): LoRA (`LoRALinear` + `add_lora`, `save_adapter`, `apply_adapter`, `merge_lora`). Congela la base, arranca como identidad exacta (B=0), guarda solo `lora_A`/`lora_B` + config y se fusiona para servir sin wrapper. Tests en `train/tests/test_adapter.py`.
- [train/math_data.py](../train/math_data.py): datos del módulo. 24 conceptos de teoría matemática en español × 3 paráfrasis (2 train, 1 val por concepto, para medir generalización de fraseo) con formato `P <|answer|> T <|end|>`, más la familia `aritmetica` de `data-gen/out-v2` (1000 train / 150 val `execute` con `<|execute|> S <|end|> <|result|> R <|answer|> A <|end|>`). El resultado de `execute` no lleva loss.
- [train/hive_math.py](../train/hive_math.py): entrena el adapter sobre `runs/base-125m-v2/ckpt/best.pt` congelado (init de filas especiales compartido), AdamW solo sobre LoRA, eval separada de teoría/aritmética, `runs/<run-id>/adapter.pt` (mejor val), `adapter-last.pt` y `metrics.jsonl`.
- Próximo paso experimental: comparar adapter vs SFT completo del tronco en teoría (olvido de aritmética/tools), y el mismo esquema para un segundo dominio (Biología o Ciencias Humanas) usando el mismo contrato.

**Resultado del smoke real `hive-math-v0`** (base `base-125m-v2` congelada, LoRA rank 8 α 16 = 1.179.648 params entrenables vs 123.999.744 congelados, archivo de adapter 4,6 MB; 1200 pasos, batch 8×2, ~3 min en RTX 5070):

|        paso | val teoría loss / tok_acc | val aritmética loss / tok_acc |
| ----------: | ------------------------: | ----------------------------: |
|         200 |             5.385 / 0.471 |                 7.947 / 0.228 |
|         400 |             4.624 / 0.533 |                 7.518 / 0.269 |
|         600 |             4.371 / 0.561 |                 7.399 / 0.292 |
| 800 (mejor) |             4.358 / 0.567 |                 7.323 / 0.311 |
|        1200 |             4.469 / 0.574 |                 7.264 / 0.329 |

Es un smoke de formato/arquitectura, no un módulo útil todavía: `tok_acc` es exactitud por token enmascarado (no respuesta exacta) y el presupuesto es corto. Confirma que el adapter entrena sobre la base compartida sin tocar el tronco y que el pipeline queda listo para escalar en la MI300X (más pasos, más datos de teoría, comparación con SFT completo).

## Contratos y comunicación

- **Contratos tipados** (inspirados en GraphQL): cada módulo declara entradas, salidas, errores, capabilities y scopes. El router valida el contrato antes de invocar; un módulo nunca recibe un payload que no entiende.
- **Sin enlaces directos entre módulos.** Si un módulo necesita a otro, emite una solicitud al router (`request(module, args, reason, budget)`); el router decide si autoriza, compone o deniega. Lo mismo para consultar memoria.
- **Node (Nodo)**: el router crea un nodo con un contrato de tarea, presupuesto de tokens/tiempo/rondas y un conjunto de módulos habilitados. Dentro del nodo comparten un blackboard y pueden leerse entre ellos; al cerrar, el router recibe el resultado, lo valida y decide. Los permisos elevados del nodo son explícitos, acotados en el tiempo y quedan en la traza (no un ACL global).
- **Transformer específico por tarea**: si la exigencia lo justifica, el router autoriza un adapter efímero inicializado desde un template, con presupuesto máximo, eval obligatoria y cache por firma de tarea. No se permite crear modelos sin control de costo.
- **Módulos propuestos por laboratorios externos**: entran como plugins con manifest firmado (formato de adapter, dominio, licencia/procedencia de datos, capabilities, evals, hash). Nunca acceso directo a pesos ni a memoria de otros tenants; se evalúan en un sandbox con datasets de aceptación antes de habilitarlos.

## Memoria, personalidad y filtros

- La **memoria** es el único lugar que filtra conocimiento y preferencias del usuario/tenant: colecciones por dominio y por tenant, permisos de lectura/escritura, búsqueda híbrida (BM25 + embeddings densos), escritura con `propose_update`/`confirm_update` y borrado verificable.
- **Personalidad** consume preferencias del namespace de memoria del usuario y se aplica como capa de estilo/comportamiento; no altera hechos ni permisos.
- **Guardrails** combinan reglas determinísticas (capabilities, contenido, presupuesto, datos salientes) con el verificador de evidencia de cada respuesta. Una denegación siempre incluye motivo y código auditable.

## Tokenizer y embeddings

- **Un solo tokenizer subword compartido** para tronco, router y todos los módulos: es requisito para compartir embeddings y para que el contenido circule dentro de un nodo. Hoy es GPT-2 BPE (50.304 filas con tokens especiales). Los tokens especiales de acción/rol existen; los IDs de módulo/nodo van como campos del contrato, no como tokens.
- **Embeddings de memoria separados del LM**: un encoder de oraciones multilingüe (español) independiente de la dimensión y el vocabulario del tronco; se usa para densidad y se combina con BM25. El namespace define qué colección ve cada tenant.
- Para una base nueva (350M), medir **bytes/token** en español, código y ciencia contra GPT-2 antes de fijar vocabulario; un BPE equilibrado puede reducir secuencias 10–25%. Si V3 sigue sobre los pesos de v2, mantener GPT-2 (cambiar tokenizer invalida el checkpoint).
- **Tokenizer-free (Byte Latent Transformer / BLT)**: fuera de V3.0. Exige arquitectura y pretrain desde cero; a 124M–1B con tools y contratos tipados el riesgo no compensa. Como spike acotado (50–125M) más adelante, sí.
- **KV cache**: se implementa en el runtime para inferencia (hoy se recalcula el prompt; las evals tardan ~4 min y el demo no tiene cache). Es una optimización obligatoria antes de servir Hive. En Hive cada adapter comparte el tronco pero mantiene su propio KV durante la generación.
- **Alternativas a KV cache (linear/hybrid attention/SSM)**: prometedoras para estado fijo, pero pueden perder recall exacto y copia de literales, que es lo que más ganó en v2 (`--copy-constraint`: +17,8 pp y recall de búsqueda 34%→90,6%). Se prueban en un A/B chico contra atención estándar antes de cambiar el tronco; no son requisito de V3.

## Looped transformers

Referencia: Elsayed, Heakl, Shaker, Khan y Khan, _Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning_ (MBZUAI, arXiv 2612.41432, 25-dic-2026; código `mbzuai-oryx/LoopedWSP`). Un bloque transformer con pesos compartidos se aplica repetidamente; un LLM escribe los pesos de un paso del algoritmo y el loop lo repite hasta terminar. Con 19.936 pesos resuelve 100% de 1.000 laberintos Maze-Hard; el mismo bloque generaliza a tamaños mucho mayores. Al entrenar esos modelos desde cero con descenso de gradiente, obtienen 0% de acierto incluso con 16× más ancho y mucha más cómputo; pasándole la mitad de los pesos escritos, el entrenamiento sí aprende (97,7%→100% con todas las attention).

Lectura para Hive:

- Lo que demuestra el paper es **expresividad y generalización de una arquitectura looped** y que **los algoritmos se pueden escribir en pesos**; no demuestra que un transformer looped entrene mejor que uno estándar ni que escale en LM general.
- Dónde sí es útil en Hive: módulos con **cómputo iterativo de profundidad variable** (teoría matemática, cadenas de pasos, consultas multi-hop al grafo, planificación de tools) con **más loops en test para casos más largos** y pesos compartidos; eventualmente transformers chicos escritos por LLM como “solucionadores” determinísticos de tareas acotadas (lo que el paper llama WSP), expuestos como tool del router.
- Dónde no: el router (decisión de 1 token; loops solo agregan latencia y vencen el propósito), y reemplazar el tronco general de 350M/1B: el costo de entrenar un looped tronco comparable es inmaduro y no hay evidencia clara de mejor pérdida por FLOP. El paper mismo muestra que la inicialización/optimización desde cero es el cuello.
- En inferencia, un bloque looped necesita estado/KV por loop o recomputar; el costo crece con loops × capas efectivas. Hay que medirlo contra una baseline estándar con igual FLOPs por token.

### Sonda empírica (en este repo)

`train/looped_probe.py`: task sintética de pointer-chasing en un grafo funcional (12 aristas mezcladas, cadena de largo k + ruido, consulta `? q`, respuesta = nodo tras k saltos). Se entrena k∈{1,2,3,4} y se evalúa k∈{5,6,7,8} (extrapolación de largo), comparando:

- `std2`: 2 bloques distintos; `std4`: 4 bloques distintos.
- `loop1x2` / `loop1x4`: 1 bloque compartido aplicado 2 o 4 veces (mismo cómputo por token que std2/std4, ~⅔ menos parámetros).
- Los looped además se evalúan con más loops en test (adaptación de cómputo).

Resultados: ver `docs/experiments/looped-probe.md` (se completa al terminar la corrida). Sirve para decidir si un módulo de razonamiento iterativo de V3 nace looped o no.

## Evaluación y métricas

- **Ruteo**: acción correcta, precisión/recall de denegaciones, motivos inválidos, tasa de escalado a nodo, loops/pasos por tarea, latencia y costo por respuesta.
- **Módulos**: eval propia por dominio (teoría y herramientas), dentro de su contrato, con datos privados aislados.
- **Hive end-to-end**: exactitud, alucinaciones (abstención/evidencia), tareas con módulo deshabilitado (debe denegar correctamente), tareas que requieren dos módulos vía nodo.
- **Ablaciones**: monolítico (router v2) vs Hive; adapters vs fine-tune completo; con/sin nodos; con/sin personalidad; borrado de tenant.

## Escalera de cómputo y créditos AMD

Créditos del AMD AI Developer Program: ~USD 100 ≈ **50 h de 1× MI300X** (o tramos iniciales de ~25 h; confirmar en la cuenta). Estimaciones con MFU 25–35% y 6·N·D tokens (a validar con benchmark ROCm de 200 pasos antes de gastar):

| Corrida               | Tokens |   RTX 5070 |  1× MI300X |
| --------------------- | -----: | ---------: | ---------: |
| Base 124M             |   474M | 2 h 36 min | ~20–35 min |
| SFT router 3000 pasos |    49M |    ~14 min |   ~2–4 min |
| Ablaciones + evals    |      — |       ~1 h | ~30–60 min |
| Base 350M             |     7B |          — |   ~12–18 h |
| Base 1B               |    20B |          — |   ~70–95 h |

Orden sugerido: (1) benchmark ROCm/compile en la MI300X; (2) ablaciones pendientes (`answer_only`, router sin grafo); (3) base 350M con datos v2; (4) primer experimento Hive con 2 módulos (Matemática + un dominio) sobre 350M; (5) 1B solo con más créditos o DDP/FSDP en multi-GPU (el trainer actual no soporta distribuido).

## Complejidad vs escala (crítica a tener en cuenta)

A 124M–350M el mayor riesgo de Hive es la **complejidad prematura**: router + módulo + guardrails + memoria híbrida + nodos es más de un forward por pedido, y el overhead de orquestación/latencia puede comerse la ventaja de un modelo chico (sobre todo en edge). Mitigaciones de diseño:

- **MVP con presupuesto de saltos**: en V3.0 como máximo un router-pass + un módulo. Nada de nodos, transformers efímeros ni memoria densa todavía. Cada salto extra debe pagar su costo medido (latencia p50/p95, RAM, VRAM).
- **Router barato**: vive sobre la misma base, decide en un token y reutiliza el prefill del prompt si se puede; conviene medirlo aparte (router como clasificador pequeño/head) antes de duplicar el tronco. Ojo: si los módulos son LoRA sobre la misma base, el KV depende del adapter activo; no se puede compartir KV entre módulos distintos sin recomputar.
- **LoRA por dominio, no copias de la base**: base única en memoria + deltas chicos (~5 MB por adapter rank 8 en 124M) y switch de adapter; los módulos nuevos se cargan solo si el tenant los habilita.
- **Memoria**: arrancar con BM25/grafo (ya existe) y sumar dense recién si mejora recall medible; la búsqueda híbrida agrega índice y latencia.
- **Lo que más pesa en edge es más mundano que lo exótico**: tokenizer en español/código (medir bytes/token y entrenar vocabulario propio si justifica), KV cache en runtime, cuantización de la base/módulos y presupuesto de generación. Eso va antes que atención linear o looped en el tronco.
- **El cuello real es el router**: con v2 la acción correcta en hechos fue 46,7% y en externo 32,4%. Hive no arregla eso; concrete first step: mejorar el router y recién después multiplicar módulos.

## Roadmap

- **V3.0 (MVP: base compartida + adapters + contrato)**: tokenizer compartido (medir bytes/token), 1–2 adapters de dominio (Matemática + Biología/Humanidades), router con acciones de módulo/denegar, política determinística, KV cache en runtime, eval con 2 módulos y presupuesto de latencia. Sin nodos ni memoria híbrida.
- **V3.1 (memoria y personalidad)**: memoria híbrida multi-tenant, preferencias, nodos con blackboard y presupuesto, módulos externos con manifest.
- **V3.2 (cómputo adaptativo)**: módulo looped si la sonda y el benchmark en 124M/350M lo justifican; transformer efímero por tarea / WSP como tool.

## Decisiones abiertas

Propuestas y plan de ejecución en [hive-v3-plan.md](hive-v3-plan.md) (#37).

- ¿V3 entrena base nueva con tokenizer propio (350M) o arranca de v2? Propuesta: medir bytes/token primero; entrenar 350M con tokenizer propio solo si achica ≥10% las secuencias, manteniendo v2 como control y arrancando los prototipos sobre 124M.
- ¿Qué dominio piloto acompaña a Matemática: Biología o Ciencias Humanas? Propuesta: Biología.
- ¿El router de Hive sigue siendo el LM de 124M/350M con cabeza de tokens especiales o un modelo aparte más chico entrenado sobre trayectorias? Propuesta: sigue sobre la base compartida en V3.0.
- ¿Se permite que un nodo escriba en memoria o solo el módulo Memoria? Propuesta: el nodo solo propone (`propose_update`); confirma Memoria (`confirm_update`).
