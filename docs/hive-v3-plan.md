# Hive v3 — plan de ejecución

Plan derivado de [hive-v3.md](hive-v3.md) (2026-12-29). Ordena los issues abiertos de Hive (#37–#41), fija las decisiones que faltaban y marca qué se puede hacer local y qué depende de créditos AMD o del trainer distribuido.

## Decisiones propuestas (#37)

| Decisión                            | Elección propuesta                                                                                                                                                                                                                                       | Por qué                                                                                                                                                                                                                                |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tokenizer / base                    | Medir primero bytes/token en español, código y ciencia contra GPT-2. Si un tokenizer propio de 48k–50k achica ≥10% las secuencias, entrenar la base nueva de 350M con ese vocabulario. Si no, arrancar V3 de v2 con GPT-2. Retener 124M v2 como control. | Cambiar tokenizer invalida el checkpoint v2. La ganancia tiene que justificar entrenar desde cero; la medición es barata y local. Mientras tanto, los prototipos de contrato/adapter/router corren sobre 124M v2 sin esperar créditos. |
| Dominio piloto además de Matemática | **Biología**                                                                                                                                                                                                                                             | Tiene hechos, terminología y relaciones verificables (buen fit con retrieval en grafo) y es fácil de evaluar aparte de Matemática (simbólica + `execute`). Humanidades queda para después.                                             |
| Forma del router                    | **El router sigue sobre la base compartida** con los tokens especiales de acción (arquitectura v2), extendido con `llamar_módulo` y `denegar`. No se entrena un modelo aparte en V3.0.                                                                   | Ya existe y rinde (86.7% de acción en sintético); un segundo forward suma latencia y memoria y necesita trayectorias etiquetadas. Se evaluará como ablación una cabeza clasificadora chica solo si la latencia lo pide.                |
| Escritura en memoria desde un nodo  | **Los nodos solo proponen** (`propose_update`); solo el módulo Memoria confirma (`confirm_update`) con política, tenant y auditoría.                                                                                                                     | Mantiene el grafo auditable y el borrado por tenant verificable; los permisos elevados del nodo no se vuelven ACL global.                                                                                                              |

## Fases

### H0 — Contratos y medición local (1–2 días, RTX 5070)

1. Medir bytes/token de GPT-2 vs tokenizers candidatos (BPE 48k/50k entrenado en corpus ES/código/ciencia) sobre un held-out chico. Decidir tokenizer de 350M con el umbral de 10%.
2. Definir en código los contratos tipados: manifest de módulo (dominio, capabilities, scopes, versión, eval), acciones nuevas del router (`llamar_módulo`, `denegar` con motivo estructurado) y contrato de Nodo (presupuesto, blackboard, permisos acotados).
3. Generar datos sintéticos de ruteo con acciones de módulo y denegación (mismo generador verificable de `data-gen/`), sin tocar el eval externo.

### H1 — Hive sobre 124M v2 (sin créditos)

4. Router v3 sobre `base-125m-v2`: SFT con las dos acciones nuevas; eval de acción, precisión/recall de deny y motivos inválidos.
5. Cerrado #38: comparar adapter de Matemática (`train/adapter.py`, `hive_math.py`) contra SFT completo del tronco, midiendo olvido de aritmética/tools; agregar Biología con el mismo contrato y un segundo adapter.
6. Evaluación end-to-end mínima: tareas de módulo único, módulo deshabilitado (debe denegar) y presupuesto de latencia p50/p95.

### H2 — Escala 350M (requiere #41)

7. Benchmark ROCm/compile de 200 pasos en la MI300X (`#41`) y enviar las solicitudes de `docs/applications/README.md` (TRC, Nebius, CloudRift, Anthropic).
8. Entrenar base 350M con datos v2 (y tokenizer decidido en H0) en 1× MI300X (~12–18 h estimadas), evaluar contra 124M (#40).
9. Repetir router v3 + adapters Matemática/Biología sobre 350M. 1B solo si hay más créditos o `#39` DDP/FSDP.

### H3 — V3.0 MVP

10. Base compartida + 1–2 adapters + contrato + guardrails determinísticos + KV cache; máximo un router-pass + un módulo por pedido. Sin nodos, memoria densa ni looped.
11. Eval: exactitud, alucinaciones/abstención, denegaciones correctas, tareas con dos módulos vía nodo (fuera de V3.0, preparada para V3.1), latencia/costo, ablación monolítico vs Hive.

### H4 — V3.1 / V3.2

12. V3.1: memoria híbrida multi-tenant (dense recién si mejora recall medible), personalidad, nodos con blackboard y presupuesto, plugins con manifest firmado.
13. V3.2: módulo looped solo si la sonda (`docs/experiments/looped-probe.md`) y el benchmark en 124M/350M lo justifican; transformers efímeros/WSP como tool.

## Dependencias y bloqueos

- #37 (decisiones) → H0/H1 sin bloqueo; las decisiones de arriba son propuestas a confirmar por Faku.
- #38 y #39 no bloquean H1/H2; #38 se hace en H1, #39 recién hace falta para 1B.
- #40 y #41 están acoplados: sin créditos AMD no hay 350M; el benchmark ROCm es el primer gasto.
- #34 (d1.2) sigue bloqueado por `LIQUID_API_KEY`; no afecta a Hive.
