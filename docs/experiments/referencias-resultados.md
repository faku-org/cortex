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

## Calibración (corregida)

El primer evaluador puntuaba `acc_action` contra la primera acción, y en una cadena esa acción es siempre `search` mientras que `target` describe el desenlace (`execute` o `abstain`). Resultado: `rules-ref-v1` daba 0.000 en todos los tests. Desde v0.6.2, en la familia `reglas` se compara la acción final (`pred_final`); en las otras familias se sigue comparando la primera acción. Los JSON guardados se re-puntuaron sin volver a inferir: las llamadas y la acción final ya estaban registradas. Exactitud, alucinaciones y firmas no cambian.

| test         | pesos acc_action | pesos ECE desenlace | ref + copy-check acc_action | ref + copy-check ECE desenlace |
| ------------ | ---------------- | ------------------- | --------------------------- | ------------------------------ |
| vistas       | 1.000            | 0.333               | 1.000                       | **0.031**                      |
| nuevas       | 1.000            | 0.910               | 0.573                       | 0.528                          |
| forma_nueva  | 1.000            | 0.981               | 0.575                       | 0.965                          |
| inexistentes | 0.000            | 0.980               | 0.900                       | **0.066**                      |

ECE desenlace = confianza del router contra "la respuesta final fue correcta" (`ece_outcome`).

- Pesos tiene `acc_action` 1.000 porque siempre ejecuta, pero su confianza no dice nada sobre si va a acertar: ECE desenlace de 0.91 a 0.98 fuera de `vistas`.
- Referencia está bien calibrada donde la búsqueda resuelve el caso (`vistas` 0.031, `inexistentes` 0.066), y mal calibrada en `nuevas` y `forma_nueva`.
- Causa: la confianza que se mide es la de la primera decisión (buscar), que casi siempre es correcta. Lo que falla después, el `execute` que sigue a la búsqueda, no tiene su propia confianza. Para que la calibración diga algo en una cadena hace falta confianza por paso, o en el paso final.

## Siguiente

- Confianza del último paso de la cadena (`_next_is_execute` ya calcula la distribución) y calibrarla aparte.
- `forma_nueva`: probar datos con más variación de forma, o que la tarjeta del grafo traiga el script de ejemplo.
- Copy-check por condición: activarlo solo cuando la fuente del dato es una herramienta. Nota: la variante `copy-check` también activa `--search-check`, que es lo que produce las abstenciones en `inexistentes`.
