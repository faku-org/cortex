# orb/

El orbe, sus resortes (`../motion/`) y sus escenas (`../styles/`) vienen de `wefaber/cortex-site` (24df8f3), que es la fuente del estilo: su `DESIGN.md` manda. Se copiaron en vez de compartirse porque son dos usos con partes distintas.

Lo propio de este repo:

| Archivo     | Qué cambia                                                                                                            |
| ----------- | --------------------------------------------------------------------------------------------------------------------- |
| `net.ts`    | La red de adentro: un punto por cada validación que mejoró a todas las anteriores, con cables a los dos más cercanos. |
| `shader.ts` | Además de la red, los embudos: mientras entrena, líneas que caen de la pared al centro.                               |
| `moods.ts`  | El ánimo sale de cuánto aprendió el modelo y de si está entrenando, no de una acción elegida.                         |
| `scenes.ts` | Cinco escenas, con dos orbes en Comparar.                                                                             |
| `pace.ts`   | Tope de 60 cuadros por segundo, 25 en reposo: el entrenamiento usa la misma placa.                                    |

Quedaron afuera la apertura, el anillo, la rueda y la cuenta del slider.
