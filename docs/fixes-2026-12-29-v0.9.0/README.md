# Brechas abiertas (v0.9.0) — 29/12/2026

Lista pedida por Faku: qué falta hoy en Cortex. Cada ítem es un issue.

## Herramientas y memoria

- [x] Sandbox QuickJS real para `execute` — #21
- [x] Recuperación WeGraph en vivo (hoy `graph.json` + BM25) — #22
- [x] Trazas de WeGraph en Code Mode — #23
- [x] Escritura con `propose_update` / `confirm_update` — #24
- [x] KV cache en el runtime — #25
- [x] Gramática completa para `execute` (validar durante la decodificación) — #26
- [x] Entrenar copia de literales y `not_found` (hoy flags de decodificación) — #27

## Router y calidad

- [ ] El router no generaliza al mundo externo (GSM8K-es 0%, PopQA 2.5%) — #28
- [ ] La calibración no transfiere al externo (ECE 0.32) — #29
- [ ] Aritmética fácil se rutea a `answer` y falla — #30
- [ ] Ampliar variedad de plantillas de imposibles y `unknown` — #31
- [ ] ECE de resultado 0.475 — #32

## Experimentos

- [ ] Ablaciones `answer_only + abstain` y `router sin grafo` — #33
- [ ] Comparación con d1-Omni y d1.2 — #34
- [ ] Integrar Cortex como `RESPONDER=local` en el evaluador de WeGraph — #35
- [ ] Sonda looped: 20k pasos × 3 seeds sobre la tarea corregida — #36
- [ ] Decisiones abiertas de Hive v3 — #37
- [ ] Adapter vs SFT completo y segundo dominio — #38
- [ ] Soporte DDP/FSDP en el trainer — #39
- [ ] Entrenar base 350M y 1B — #40
- [ ] Benchmark ROCm en MI300X y enviar solicitudes de cómputo — #41

## Producto e infraestructura

- [ ] Reiniciar `fakusys/cortex-demo` (quedó en missing; el token da 403) — #42
- [ ] Actualizar versión en README y `docs/README.md` a v0.9.0 — #43
