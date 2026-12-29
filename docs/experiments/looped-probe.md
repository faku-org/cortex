# Sonda: looped transformer vs estándar (pointer-chasing)

Fecha: 2026-12-27. Script: [train/looped_probe.py](../../train/looped_probe.py). Crudos: `runs/looped-probe/` (no versionado).

## Pregunta

¿Conviene que Hive v3 use bloques looped (pesos compartidos, aplicados varias veces) en lugar de un transformer estándar? ¿Y qué dice el paper _Looped Weight-Space Programming_ (arXiv 2612.41432)?

## Artefactos del paper (verificados)

Clonado `mbzuai-oryx/LoopedWSP` en `E:/Proyectos/_scratch/LoopedWSP`; sus transformers escritos por LLM son pesos numpy `float64` con loops fijos en la config (`weights/run.py`). Corrí:

- `parity`, 64 bits: **100/100** contra el chequeo independiente.
- `chains`, 10 saltos: **100/100**.
- `graph`, 20 nodos (~30 aristas): **50/50**.
- Ejemplos puntuales de `boolean_expressions` y `dyck_languages`: OK.

Reproducen. El paper escribe los pesos sin gradientes; entrenar la misma arquitectura desde cero les dio 0% en Maze-Hard (incluso 16× más ancha) y el entrenamiento recién aprende con los pesos de atención escritos. Mezclar 0,01% de pesos aleatorios los lleva de 100% a 0%.

## Sonda propia

Grafo funcional de 16 nodos, 12 aristas mezcladas (cadena de largo k + ruido), prompt `BOS [u v ;]*12 ? q`, target = nodo a k saltos. Entrena con k∈{1,2,3,4} (131.072 ejemplos, AdamW OneCycle lr 3e-3, batch 128) y evalúa k∈{1..8} (512 por k) con RTX 5070. Chance = 1/16 = 6,25%; atajo “elegir un nodo sin salida” = 25%.

### Corrida 1: 20.000 pasos × 3 seeds (tarea con atajo)

| Modelo    | Bloques/loops |  Params | k 1–4 (in-dist) | k 5–8 (extrap) |      loops ×8 en test | tiempo/seed |
| --------- | ------------- | ------: | --------------: | -------------: | --------------------: | ----------: |
| `std2`    | 2 distintos   | 227.712 |           0,568 |          0,667 |                     — |     164,5 s |
| `std4`    | 4 distintos   | 449.664 |           0,578 |          0,664 |                     — |     282,7 s |
| `loop1x2` | 1 bloque ×2   | 116.736 |           0,568 |          0,671 |                 0,007 |     157,4 s |
| `loop1x4` | 1 bloque ×4   | 116.736 |           0,571 |          0,667 | 0,28 (0,15/0,15/0,54) |     283,0 s |

- A igual cómputo por token, **looped empató al estándar** con ½–¼ de los parámetros (`loop1x2` = `std2`, `loop1x4` ≈ `std4`), no lo superó.
- No hubo extrapolación diferencial: k 5–8 quedó por encima de k 1–4 por un **atajo del generador**: el terminal era un nodo sin salida que aparecía como objetivo de arista, y con más k los otros 3 nodos sin salida solían no aparecer como objetivo; el modelo podía filtrar el terminal sin recorrer la cadena. Los números de k 5–8 están inflados (~4 candidatos → ~25% de azar, más el atajo).
- Más loops en test **rompió** (fuera de distribución): `loop1x2` ×8 ≈ 0–1%; `loop1x4` ×8 ≈ 0,15–0,54 según seed.

### Corrida 2: corrección del atajo, 8.000 pasos × 1 seed (piloto)

Se corrigió el generador para que los 4 nodos sin salida aparezcan todos como objetivo (sin pista estructural). Con 8.000 pasos (semilla 0, 1 seed):

| Modelo    | k 1–4 | k 5–8 |        loops ×8 |
| --------- | ----: | ----: | --------------: |
| `std2`    | 0,244 | 0,249 |               — |
| `std4`    | 0,253 | 0,245 |               — |
| `loop1x2` | 0,242 | 0,240 | 0,22 (promedio) |
| `loop1x4` | 0,267 | 0,240 | 0,24 (promedio) |

Train loss ≈ 1,38–1,39 ≈ ln 4 (25% del atajo de 4 candidatos): a 8k pasos **ningún modelo aprendió** la tarea corregida; empatados cerca del azar estructural.

### Corrida 3: tarea corregida, 20.000 pasos × 3 seeds

Crudos: `runs/looped-probe/corrected-20k-seed{0,1,2}.json`. Step, batch, lr y datos iguales a la corrida 2; solo cambia a 20k pasos.

| Modelo    | Bloques/loops |  Params |               k 1–4 (in-dist) | k 5–8 (extrap) |                      loops ×8 | tiempo/seed |
| --------- | ------------- | ------: | ----------------------------: | -------------: | ----------------------------: | ----------: |
| `std2`    | 2 distintos   | 227.712 | 0,259 (0,268 / 0,251 / 0,259) |          0,248 |                             — |       128 s |
| `std4`    | 4 distintos   | 449.664 | 0,259 (0,268 / 0,256 / 0,254) |          0,248 |                             — |       210 s |
| `loop1x2` | 1 bloque ×2   | 116.736 | 0,263 (0,257 / 0,267 / 0,264) |          0,252 | 0,178 (0,231 / 0,239 / 0,065) |       127 s |
| `loop1x4` | 1 bloque ×4   | 116.736 | 0,262 (0,268 / 0,250 / 0,269) |          0,250 | 0,254 (0,254 / 0,258 / 0,251) |       218 s |

- Train loss final 1,36–1,38 ≈ ln 4: tampoco a 20k pasos ningún modelo **aprende** la tarea corregida; los cuatro quedan en el azar estructural (25%) tanto en k 1–4 como en k 5–8.
- `loop1x4` con 8 loops en test queda en 0,25; `loop1x2` baja a 0,18 (una seed 0,065): forzar más loops no ayuda.
- La corrección eliminó el atajo de la corrida 1, pero dejó una tarea demasiado difícil para este tamaño/entrenamiento (el modelo no pasa de predecir uno de los 4 nodos sink). La sonda no puede comparar looped vs estándar sobre esta tarea; para decidir haría falta un curriculum (k=1 primero, más datos o modelo más grande) o una tarea más fácil donde ambas arquitecturas aprendan.

## Lectura

1. **El paper no dice que entrenar looped sea mejor**: dice que un bloque looped puede representar algoritmos iterativos, que los pesos se pueden escribir sin gradientes y que generaliza largo cuando el algoritmo está escrito. Entrenar desde cero es el cuello (0% en su experimento).
2. **En nuestra sonda** inicial looped empató al estándar con menos parámetros pero no extrapoló; forzar más loops en test falló. En la tarea corregida (más difícil) ambos quedaron sin aprender a 8k y tampoco a 20k×3: a igual cómputo no hay evidencia de ventaja looped.
3. **Para Hive v3.0**: no usar looped en tronco ni router. Mantener transformer estándar + KV cache. Los módulos de razonamiento iterativo (multi-hop, pasos matemáticos, planificación) pueden probar looped más adelante con curriculum de loops y comparación a iguales FLOPs; y los transformers WSP escritos por LLM tienen sentido como **tool/plugin especializado por tarea** (manifest, eval, límites), no como conocimiento general.
