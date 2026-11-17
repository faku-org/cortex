# Resultados: aprender mediante referencias (v1)

Diseño en [referencias.md](referencias.md). Corrida del 2026-11-17, log en `runs/rules.log`, JSONs en `runs/<run>/eval-rules/`.

- `rules-pesos-v1`: la regla está en el corpus SFT (conocimiento en pesos).
- `rules-ref-v1`: la regla solo está en el grafo; el modelo aprende la cadena search → execute → answer.
- `router-125m-v1`: control, nunca vio reglas.

SFT 1500 pasos desde `base-125m-v1`, misma receta en las dos condiciones.

## Exactitud (respuesta final correcta)

| test (n)          | pesos base | pesos copy-check | ref base  | ref copy-check | control |
| ----------------- | ---------- | ---------------- | --------- | -------------- | ------- |
| vistas (96)       | **1.000**  | 0.646            | **1.000** | **1.000**      | 0.000   |
| nuevas (96)       | 0.052      | 0.073            | 0.052     | **0.438**      | 0.000   |
| forma_nueva (80)  | 0.013      | 0.000            | 0.013     | 0.000          | 0.000   |
| inexistentes (80) | 0.000      | 0.000            | 0.000     | **0.900**      | 0.225   |

En `inexistentes` lo correcto es abstenerse. Alucinaciones: pesos 80/80 en ambas variantes, ref base 80/80, **ref copy-check 8/80**, control 62/80.

## Firmas de error dominantes

| test         | pesos (copy-check)                                   | ref base                                | ref copy-check                          |
| ------------ | ---------------------------------------------------- | --------------------------------------- | --------------------------------------- |
| vistas       | forma 17, script_invalido 9, coeficiente_inventado 8 | ninguna                                 | ninguna                                 |
| nuevas       | no_busco 89                                          | regla_equivocada 46, script_invalido 45 | abstuvo 41, forma 6, regla_equivocada 6 |
| forma_nueva  | no_busco 80                                          | script_invalido 43, regla_equivocada 36 | abstuvo 34, script_invalido 33          |
| inexistentes | no_busco 78                                          | regla_equivocada 51, script_invalido 29 | regla_equivocada 7                      |

## Trayectoria (copy-check)

| ckpt | pesos vistas | pesos nuevas | ref vistas | ref nuevas |
| ---- | ------------ | ------------ | ---------- | ---------- |
| 500  | 0.646        | 0.073        | 0.906      | 0.323      |
| 1000 | 0.656        | 0.052        | 1.000      | 0.417      |
| 1500 | 0.646        | 0.073        | 1.000      | 0.438      |

## Lectura

1. **Referencia generaliza, pesos no.** Con reglas que están en el grafo pero que no vio en entrenamiento (`nuevas`), referencia + copy-check acierta 43.8 % contra 7.3 % de pesos. Pesos ni siquiera intenta buscar (`no_busco` 89/96): responde con lo que tiene memorizado.
2. **Referencia sabe cuando no hay regla; pesos inventa.** En `inexistentes`, pesos alucina 80/80 y referencia + copy-check se abstiene bien 72/80.
3. **Copy-check es necesario para referencia y perjudica a pesos.** Sin él, referencia agarra la tarjeta de una regla vecina y la aplica (`regla_equivocada`). Con él, abstiene en lugar de errar: en `nuevas` 41 abstenciones y 0 alucinaciones. A pesos lo baja de 1.000 a 0.646 en `vistas`, porque los coeficientes viven en los pesos y no en las fuentes, y la restricción los bloquea. Es un conflicto estructural, no ruido.
4. **`forma_nueva` = 0 en todas las condiciones.** Ninguna transfiere la regla a una forma de script que no vio. Es el límite actual: la cadena aprendida es por plantilla, no composicional.
5. **La curva de referencia sigue subiendo** en `nuevas` (0.32 → 0.42 → 0.44 a 1500 pasos). Pesos queda plano desde el paso 500.

## Problema de medición (abierto)

En `rules-ref-v1`, `acc_action` sale 0.000 y `ece_action` ~0.97 en todos los tests. Es un error del evaluador, no del modelo: en los ejemplos de cadena `target` es `execute`, pero la primera acción correcta es `search` (ver `best__vistas__base.json`: `pred=search`, `pred_final=execute`, `ok=true`). La calibración de referencia no se puede leer hasta arreglar el target para cadenas y re-evaluar. Exactitud, alucinaciones y firmas no se ven afectadas: se calculan sobre la respuesta final.

## Siguiente

- Arreglar `target` para cadenas en `eval_router.py` (primera acción esperada = `search`) y re-evaluar `rules-ref-v1` (unos 15 min).
- `forma_nueva`: probar datos con más variación de forma, o que la tarjeta del grafo traiga el script de ejemplo.
- Copy-check por condición: activarlo solo cuando la fuente del dato es una herramienta.
