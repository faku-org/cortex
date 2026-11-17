# Compute applications (drafts)

Borradores para pedir cómputo. **No enviados.** Faku revisa y envía. Números reales del 2026-11-17 (ver `docs/results-2026-11-17.md`). Actualizar si hay corridas nuevas.

Estado de cada programa (verificado el 2026-11-17, confirmar en la página oficial antes de enviar):

| Programa                                                                                 | Qué da                                                                | Elegibilidad                                                                                  | Estado para nosotros                                                             |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| [TPU Research Cloud](https://sites.research.google/trc/about/)                           | TPUs gratis (cluster de 1000+), hay que publicar/compartir resultados | Investigadores; históricamente abierto fuera de academia                                      | **Aplicable.** Requiere portar a JAX o PyTorch/XLA                               |
| [Nebius Research Grants](https://nebius.com/nebius-research-grants)                      | GPUs gratis para investigación                                        | Investigadores                                                                                | **Aplicable**                                                                    |
| CloudRift AI Grant                                                                       | USD 100–1000 en créditos, rolling                                     | Builders, investigadores independientes, open source                                          | **Aplicable**, el más accesible                                                  |
| Google Cloud Research Credits                                                            | ~USD 1000 (PhD) / ~5000 (faculty)                                     | Afiliación académica o nonprofit                                                              | Solo con afiliación universitaria                                                |
| [Anthropic Fellows](https://alignment.anthropic.com/2025/anthropic-fellows-program-2026) | Stipend + mentoría + cómputo, 4–6 meses, temas de AI safety           | Autorización de trabajo y residencia en EE.UU., Reino Unido o Canadá (según postings de 2026) | **Probablemente no elegible** desde Argentina. Confirmar si hay cohortes remotas |

Notas:

- El ángulo de seguridad (abstención calibrada, menos alucinación, memoria auditable con `propose_update`/`confirm_update`) es el que encaja con Anthropic y con TRC. Conviene destacarlo en todas.
- Pedir lo que el plan necesita, no más: la escalera 125M → 350M → 1B cuesta ~USD 400 en GPUs alquiladas (ver tabla en `docs/README.md`).

---

## Núcleo común (inglés)

**Title:** Small models that know when to look things up: a calibrated action router with external graph memory

**Summary (≈150 words).**
Large language models store knowledge in their weights and answer even when they should not. We test a different split: a small transformer (125M–1B parameters) learns _when_ to act, and the knowledge lives outside, in a versioned typed graph. A calibrated router chooses among four actions on its first token: answer from weights, search the graph, execute a short script against a typed API inside a sandbox (Code Mode), or abstain. Graph writes go through a propose/confirm step, so everything the system learns after training is auditable and reversible. We train on synthetic, verifiable traces whose correct action is known, so calibration and hallucination can be measured exactly. The question is whether a small router + memory can match much larger models on fact-dependent tasks, and whether that advantage holds or grows with scale.

**Hypotheses.**

1. With knowledge in an external graph, a 125M–300M model matches much larger models on fact-dependent tasks (prior evidence: RETRO).
2. A calibrated multi-action router reduces hallucination vs. a model that always answers, at equal compute.
3. Constraining generated scripts to a typed client (`client.d.ts`) lets a small model use tools with near-zero invalid calls.

**Current status (local, RTX 5070 12 GB).**

- 124M decoder-only baseline trained on TinyStories (1 epoch, 474M tokens): best val loss 1.32 (ppl 3.75).
- Synthetic trace generator with four families (facts in-weights / held-out / unknown, arithmetic, Code Mode queries, impossible questions), leak-free splits and an exact verifier.
- Router SFT and evaluation: same compute, same 160-example test: accuracy 41.9% vs. 3.1% for an always-answer baseline; hallucination rate 23.1% vs. 96.9%; correct abstentions 91.7%; action accuracy 86.9% with action ECE 0.065 after temperature scaling; 5% invalid scripts. Main failure mode found: the router picks the right action but miscopies literals (names, numbers) into scripts, and accepts off-target search results. Fixing literal copying and adding a not-found check are the next steps; part of the gap vs. baseline is by design (the baseline is never taught to abstain), and ablations to isolate each effect are planned.
- Training/debug UI with live loss, VRAM, calibration and run comparison.

**What compute enables.** A scaling ladder 125M → 350M → 1B (Chinchilla-style token budgets: 2.5B, 7B, 20B tokens), each with baseline vs. router+memory under identical compute. Estimated need: ~1 H100-day for 350M and ~10 hours of 8×H100 for 1B (~80 H100-hours total, ~USD 400 at market rates).

**Outputs.** Open-source code (trainer, trace generator, verifier, evaluation), released checkpoints, and a write-up with the scaling curves, including negative results.

---

## TPU Research Cloud

- Pedido: acceso a TPU v4/v5e por 30–60 días para la escalera 350M y 1B.
- Agregar: "We will port the trainer to JAX (or PyTorch/XLA) as part of the project; the 125M baseline already runs locally and will serve as the correctness reference for the port."
- Compromiso de publicación: repo público + post con curvas (TRC lo exige).

## Nebius Research Grants

- Pedido: ~80 H100-hours (o el equivalente en B200).
- Usar el núcleo común tal cual. El código ya es PyTorch con CUDA, no hace falta portar nada.

## CloudRift AI Grant

- Pedido: USD 400–1000 en créditos.
- Versión corta: summary + "current status" + "what compute enables". Marcarlo como proyecto independiente/open source.

## Anthropic

- Fellows: revisar si hay cohortes que acepten residentes fuera de EE.UU., Reino Unido o Canadá. Si no hay, no aplica.
- Alternativa a confirmar: programas de acceso para investigadores externos o de créditos de API. No verificado; buscarlo en anthropic.com antes de contar con eso.
- Si aplica, el encuadre es AI safety: calibración y abstención medidas exactamente, memoria auditable y reversible, y el router como punto único de control y monitoreo.
