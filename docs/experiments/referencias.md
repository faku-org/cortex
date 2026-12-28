# Experimento: aprender mediante referencias

Pregunta: ¿el modelo puede aplicar una regla que **leyó en el grafo** y no tiene en los pesos? ¿Y una regla que se agregó al grafo **después** de entrenar?

Si la respuesta es sí, el modelo puede evolucionar sin tocar pesos: se agrega conocimiento al grafo (con `propose_update` / `confirm_update`) y el modelo lo usa. Es la hipótesis 1 llevada de hechos a procedimientos.

## Por qué reglas inventadas

Con aritmética real no se distingue "aprendió de la referencia" de "ya lo sabía". Las reglas son operaciones con nombre inventado (`brunda`, `telso`...) y una definición que no existe en ningún corpus.

## Reglas

Una regla = nombre + forma + coeficientes. La tarjeta del grafo la define en palabras, con fórmula y un ejemplo:

> La operación brunda de a y b se define como (3·a + b + 2) mod 11. Ejemplo: brunda de 4 y 7 = 10.

Formas (operandos enteros 0–99, coeficientes chicos):

| Forma         | Definición                       | Split                       |
| ------------- | -------------------------------- | --------------------------- |
| `lineal`      | (p·a + q·b + r) mod m            | train / test                |
| `orden`       | p·max(a, b) − min(a, b)          | train / test                |
| `condicional` | si a > b: a − b, si no: p·b + r  | train / test                |
| `digitos`     | suma de los dígitos de (a·b + r) | **solo test** (forma nueva) |

## Condiciones (mismo `best.pt` base, mismos pasos, misma mezcla)

| Condición    | Dónde está la regla               | Traza de entrenamiento                                                                                               |
| ------------ | --------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `pesos`      | corpus LM (enunciado de la regla) | `P <\|execute\|> S <\|end\|> <\|result\|> R <\|answer\|> A <\|end\|>` (coeficientes de memoria)                      |
| `referencia` | solo en el grafo                  | `P <\|search\|> Q <\|end\|> <\|result\|> tarjetas <\|execute\|> S <\|end\|> <\|result\|> R <\|answer\|> A <\|end\|>` |
| control      | ninguna                           | `router-125m-v1` tal cual (no vio reglas)                                                                            |

Las dos condiciones entrenan además con el dataset principal (`data-gen/out/train.jsonl`), para no perder el resto del router.

## Tests (iguales para las tres condiciones; el grafo de eval contiene todas las reglas de test)

| Test           | Qué mide                                                                       |
| -------------- | ------------------------------------------------------------------------------ |
| `vistas`       | reglas de train con operandos nuevos                                           |
| `nuevas`       | reglas que **nunca** aparecieron en entrenamiento (agregadas al grafo después) |
| `forma_nueva`  | forma `digitos`, que no existe en train                                        |
| `inexistentes` | operaciones que no están en el grafo: hay que abstenerse                       |

`nuevas` es el test que importa. `pesos` no puede resolverlo salvo que aprenda a buscar; `referencia` sí, si de verdad lee la tarjeta.

## Qué se reporta (no un solo número)

1. Exactitud por test y condición.
2. **Firmas de error**, clasificadas automáticamente comparando el script con la tarjeta y el prompt:
   - `no_busco`: respondió o ejecutó sin buscar una regla que no tiene.
   - `regla_equivocada`: recuperó otra tarjeta y la usó.
   - `coeficiente_inventado`: un literal del script no está ni en el prompt ni en la tarjeta.
   - `operandos`: a/b mal copiados del prompt.
   - `forma`: la estructura del script no corresponde a la forma de la regla.
   - `script_invalido`, `respuesta_mental` (answer sin execute).
3. Trayectoria: la misma tabla en los checkpoints 500 / 1000 / 1500.

## Fuera de alcance (fase 2 del experimento)

Composición (`brunda de (telso de 3 y 4) y 5`, dos búsquedas encadenadas) y reglas escritas por el propio modelo vía `propose_update`.
