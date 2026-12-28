# orb/

El orbe, sus resortes (`../motion/`) y sus escenas (`../styles/`) vienen de `wefaber/cortex-site` (24df8f3), que es la fuente del estilo: su `DESIGN.md` manda. Se copiaron en vez de compartirse porque son dos usos con partes distintas.

Lo propio de este repo:

| Archivo      | Qué cambia                                                                                                                                                   |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `bridges.ts` | Dónde toca la pared cada conexión y por dónde va su señal. Son como slime: se aplanan contra la pared, se estiran al centro con cada señal y vuelven a caer. |
| `shader.ts`  | La nube: un centro y sus conexiones, que crecen con lo aprendido. Celeste y menta, los colores del sitio.                                                    |
| `moods.ts`   | El ánimo sale de cuánto aprendió el modelo y de si está entrenando, no de una acción elegida.                                                                |
| `scenes.ts`  | Cinco escenas, con dos orbes en Comparar. Inicio muestra el orbe entero mientras entrena.                                                                    |
| `pace.ts`    | Tope de 60 cuadros por segundo, 30 mientras entrena y 25 en reposo, con un píxel por píxel: usa la misma placa.                                              |

Solo de este repo: `studio.ts` y `average.ts`, el orbe solo para exportarlo a PNG desde `#/orb`. Dibuja 32 veces el mismo instante con otro grano y promedia, así la imagen sale limpia y con transparencia real.

Quedaron afuera la apertura, el anillo, la rueda y la cuenta del slider.
