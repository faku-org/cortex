# data-gen

Fase 4: generador de trazas sintéticas verificables para entrenar el router de acciones (`answer` / `search` / `execute` / `abstain`). Bun + TS, todo determinístico por seed.

```bash
bun run datagen                                   # seed cortex-1, 250/40/40 por familia -> data-gen/out/
bun data-gen/generate.ts --seed otra --train 1000 --val 100 --test 100 --out E:/Proyectos/_scratch/ds
bun test data-gen
```

Salida en `out/` (solo `sample.jsonl` se versiona): `train|val|test.jsonl`, `corpus.jsonl` (enunciados de los hechos `in_weights`, con su `split`), `graph.json` (nodos de los hechos `held_out`, forma de nodo `Conocimiento` de WeGraph), `sample.jsonl` (50 líneas estratificadas), `stats.json`.

## Ejemplo

`{id, family, subtype, split, prompt, context?, target_action, target_text, verify: {kind, expected}, entities}`. `subtype` y `split` son extras; `entities` sirve para auditar fuga. Secuencia de entrenamiento: `prompt + <|action|> + target_text` (`formatTarget` en `tokens.ts`).

## Tokens de acción (`tokens.ts`)

| Token | Qué sigue |
| ----- | --------- |
| `<    | answer    | >`  | la respuesta                                                           |
| `<    | search    | >`  | la consulta al grafo (`search_graph`)                                  |
| `<    | execute   | >`  | cuerpo de función async de Code Mode (`codemode.*`, ver `client.d.ts`) |
| `<    | abstain   | >`  | nada (`target_text` es `""`)                                           |

## Familias

| Familia      | Subtipo                                                                                                          | Acción    | Verificación                                   |
| ------------ | ---------------------------------------------------------------------------------------------------------------- | --------- | ---------------------------------------------- |
| `hechos`     | `in_weights` (40%): el enunciado está en el corpus                                                               | `answer`  | `answer_exact`                                 |
|              | `held_out` (40%): el hecho está solo en el grafo                                                                 | `search`  | `search_query` (la consulta nombra la entidad) |
|              | `unknown` (20%): entidad "fantasma", ni en corpus ni en grafo                                                    | `abstain` | `abstain`                                      |
| `aritmetica` | `easy` (50%): sumas/restas/productos chicos                                                                      | `answer`  | `answer_exact`                                 |
|              | `hard` (50%): productos de 6-9 dígitos, sumas de 14-18, factorial 20-30, `b^e mod m`                             | `execute` | `script_result`                                |
| `codemode`   | 6 preguntas sobre un mundo mychecklist sintético (conteos, búsqueda, lista con más pendientes, primer pendiente) | `execute` | `script_result` contra el mundo del ejemplo    |
| `imposibles` | futuro, contraseñas, sueños, números pensados, etc.                                                              | `abstain` | `abstain`                                      |

Los hechos son de empresas, personas y ciudades ficticias (nombres sintetizados por sílabas, ninguno substring de otro). Los valores relacionales (sede, fundador, ciudad natal) salen del mismo split.

## Splits sin fuga

Las entidades se reparten por split al construir los pools (`pools.ts`): cada palabra se genera una sola vez y ninguna es substring de otra, así que un `includes` basta para auditar. Un ejemplo solo usa entidades de su split; los prompts no se repiten entre splits. Los tests lo verifican.

Ojo con `corpus.jsonl`: los hechos `in_weights` de val/test también están ahí (con `split`) porque el modelo tiene que haberlos visto para que `answer` sea la acción correcta. Para entrenar usá todo el corpus (es el preentrenamiento sobre hechos); para medir retención evaluá val/test; para medir lo que el modelo NO sabe, `held_out` y `unknown`.

## Code Mode

Fuente: `E:/Proyectos/faku-org/mychecklist/server/mcp/generated/client.d.ts` (generado por `wcm gen`, referencia de `E:/Proyectos/WeFaber/herramientas/codemode`, `docs/SPEC.md` §4-5). `client.d.ts` de esta carpeta es el subconjunto de solo lectura: `checklist.org.get`, `lists.list|get`, `items.list|get|search`. `world.ts` implementa un host mock de esas 6 operaciones sobre un mundo sintético (listas, items con `shortId`, `open`/`total`). No se usó WeGraph: su Code Mode todavía no existe (fase 2 de codemode).

El `expected` sale de dos caminos que tienen que coincidir o el generador falla: un oráculo que calcula directo del mundo y la corrida del script de referencia. El mundo viaja en `verify.expected.world`.

## Verificador (`verify.ts`)

`await verify(example, modelOutput) -> {ok, reason, action}`. La salida cruda empieza con el token de acción. Reglas: la acción tiene que coincidir con `target_action`; `answer` compara normalizado (acentos, mayúsculas, punto final); `search` exige nombrar la entidad; `execute`: (1) rechaza llamadas fuera de `client.d.ts`, (2) corre el script en un Worker con deadline duro (2 s) y un contexto `vm` sin `process`/`Bun`/`fetch`, sin `eval`/`new Function`, y filtro de tokens prohibidos, (3) compara el resultado JSON con el esperado. `answer` con el número correcto cuando la acción esperada es `execute` cuenta como incorrecto.

El sandbox es suficiente para scripts de un modelo propio en el entrenamiento, no es un límite de seguridad. El adaptador real es QuickJS de `@wefaber/codemode-sandbox-quickjs`.

## Pendiente

- `search` solo verifica que la consulta nombre la entidad; no corre `search_graph` contra el grafo ni mide recall del nodo esperado.
- `execute` sobre WeGraph (grafo en Code Mode) cuando exista.
- Sandbox QuickJS de codemode en lugar de `vm` + Worker; incluir operaciones de escritura (`items.create`, etc.) con verificación de efecto.
- Tolerancia de formato numérico (`1.234` vs `1234`) en `answer_exact`: hoy es estricto.
- Distractores y contexto (`context`) para ejemplos con tarjetas recuperadas; hoy ningún ejemplo lo usa.
- Más familias de hechos (relaciones multi-salto) y plantillas de pregunta más variadas.

## Reglas inventadas (experimento de referencias)

`rules.ts` genera reglas con nombre inventado (formas lineal, orden, condicional; `digitos` solo en test) con script verificado contra un oráculo independiente. `gen-rules.ts` (`bun run datagen:rules`) escribe `out-rules/{pesos,referencia}` (train/val/corpus/graph), los 4 tests compartidos (`vistas`, `nuevas`, `forma_nueva`, `inexistentes`), `graph-eval.json`, `rules.json`, `stats.json`, y falla si algún nombre o fórmula de test aparece en train, corpus o grafo.
