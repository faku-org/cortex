# train

Entrenamiento PyTorch de la línea base (~124M, decoder-only, TinyStories, tokenizer GPT-2). Python 3.12 + PyTorch cu128 (la RTX 5070 es Blackwell, sm_120; necesita cu128 o más nuevo).

## Venv

Desde la raíz del repo:

```powershell
uv venv train/.venv --python 3.12
uv pip install --python train/.venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python train/.venv/Scripts/python.exe datasets tiktoken pyyaml
```

O reproducir exacto: `uv pip install --python train/.venv/Scripts/python.exe -r train/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128`.

## Verificar GPU

```powershell
train/.venv/Scripts/python.exe train/verify_gpu.py
```

Imprime versión de torch, `cuda.is_available()`, nombre de la GPU y corre una matmul bf16 en cuda.

## Smoke test (200 pasos)

```powershell
cd train
$env:PYTHONPATH="."; .venv/Scripts/python.exe train.py --run-id smoke
```

Opciones: `--config <json>`, `--run-id`, `--max-steps N`, `--grad-checkpointing`, `--ckpt-interval N`, `--resume`. La primera corrida descarga y tokeniza TinyStories (40k historias train, 2k val) a `train/data/` (ignorado por git).

Resultado de referencia (RTX 5070 12 GB, micro-batch 8 x ctx 512 x accum 4 = 16 384 tok/paso): ~46k tokens/s, VRAM pico 6.55 GB, val loss 4.64 -> 3.75 en 200 pasos.

## Config

`configs/base-125m.json`: modelo (12 capas, 768, 12 cabezas, ctx 512, vocab 50304) e hiperparámetros (AdamW, cosine LR con warmup, bf16, `grad_checkpointing`, `compile`).

## Logging (contrato fijo, lo consume la UI)

Cada run escribe en `runs/<run_id>/` (raíz del repo, ignorado por git):

- `config.json`: hiperparámetros + `n_params`.
- `metrics.jsonl`: una línea por paso, flush por línea:
  `{"run","step","t","split":"train"|"val","loss","ppl","lr","tokens_per_s","vram_gb"}`.
  Las líneas `val` se emiten cada `eval_interval` pasos y en el último; `tokens_per_s` y `vram_gb` repiten el último valor de train.

## Checkpoints y resume

Cada run guarda en `runs/<run_id>/ckpt/` (escritura atómica: `.tmp` + rename):

- `last.pt`: modelo, optimizer, step, RNG (numpy/torch/cuda), `best_val` y config. Cada `ckpt_interval` pasos (default 1000, o `--ckpt-interval N`) y al terminar.
- `best.pt`: mejor val loss (se actualiza en cada eval).

Retomar: `train.py --run-id <id> --resume` (usa la config guardada en `last.pt`; `--max-steps` extiende/pisa). Descarta de `metrics.jsonl` las líneas con `step` posterior al checkpoint y sigue agregando, sin huecos ni duplicados. El RNG de datos se restaura: la continuación es determinista (mismo loss que el run sin corte).

## Dataset completo

`data.train_stories: null` = TinyStories completo (2.12M historias, 473 992 236 tokens). Se tokeniza una vez (~3 min) a `train/data/train-full.bin` (escritura atómica) y se reusa.

## Run largo: base-125m-v1

Config `configs/base-125m-full.json`: dataset completo, 1 epoch = 28 930 pasos (473 992 236 / 16 384), warmup 578 (~2%), eval cada 500, ckpt cada 1000. ETA ~2 h 50 min a ~46k tok/s.

Lanzar desacoplado (sobrevive a la sesión), desde la raíz del repo:

```powershell
mkdir runs/base-125m-v1
Start-Process -FilePath "$PWD\train\.venv\Scripts\python.exe" `
  -ArgumentList 'train.py','--config','configs\base-125m-full.json','--run-id','base-125m-v1' `
  -WorkingDirectory "$PWD\train" -WindowStyle Hidden `
  -RedirectStandardOutput "$PWD\runs\base-125m-v1\train.log" `
  -RedirectStandardError "$PWD\runs\base-125m-v1\train.err.log" -PassThru
```

Seguir: `Get-Content runs/base-125m-v1/train.log -Tail 5 -Wait`.

Parar: `taskkill /PID <pid> /T /F` (el PID es el del launcher del venv; `/T` mata el hijo). Retomar desde el último checkpoint: mismo `Start-Process` agregando `'--resume'` a los argumentos (sin `--config`).
