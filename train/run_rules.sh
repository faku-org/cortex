#!/usr/bin/env bash
# Experimento de referencias (docs/experiments/referencias.md): SFT de las dos condiciones, calibracion y evals.
# Uso (desde train/):  bash run_rules.sh        Requisitos: bun datagen:rules hecho (data-gen/out-rules), runs/base-125m-v1.
# Log: ../runs/rules.log. Salidas: ../runs/<run>/eval-rules/<ckpt>__<test>__<variante>.json
set -u
cd "$(dirname "$0")"
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
RUNS=../runs
DATA=../data-gen/out-rules
BASE=$RUNS/base-125m-v1/ckpt/best.pt
TESTS="vistas nuevas forma_nueva inexistentes"
mkdir -p "$RUNS"
exec > >(tee -a "$RUNS/rules.log") 2>&1
log() { echo "[$(date +%H:%M:%S)] $*"; }

[ -f "$BASE" ] || { log "falta $BASE"; exit 1; }
[ -f "$DATA/test-vistas.jsonl" ] || { log "faltan datos: bun run datagen:rules"; exit 1; }

# 1) SFT: 1500 pasos desde el base, ckpts intermedios cada 500 (step-500.pt, step-1000.pt, step-1500.pt)
for cond in pesos referencia; do
  id=rules-$([ "$cond" = pesos ] && echo pesos || echo ref)-v1
  if [ -f "$RUNS/$id/ckpt/best.pt" ]; then log "SFT $id ya existe, salto"; continue; fi
  log "SFT $id ($cond)"
  $PY sft.py --init "$BASE" --run-id "$id" --max-steps 1500 --ckpt-interval 500 --data-dir "$DATA/$cond" || { log "SFT $id fallo"; exit 1; }
  log "calibrar $id"
  $PY calibrate.py --ckpt "$RUNS/$id/ckpt/best.pt" --val "$DATA/$cond/val.jsonl" || log "calibrate $id fallo (sigo)"
done

# 2) Evals: 4 tests x (base | copy+check), en best.pt, step-500/1000/1500 y el control router-125m-v1
evalrun() { # <run> <ckpt-file> [tests] [variantes]
  local run=$1 ck=$2 path="$RUNS/$1/ckpt/$2" t v flags tests=${3:-$TESTS} variants=${4:-"base copy-check"}
  [ -f "$path" ] || { log "sin $path"; return; }
  mkdir -p "$RUNS/$run/eval-rules"
  for t in $tests; do
    for v in $variants; do
      flags=""; [ "$v" = copy-check ] && flags="--copy-constraint --search-check"
      log "eval $run/$ck $t $v"
      $PY eval_router.py --ckpt "$path" --test "$DATA/test-$t.jsonl" --graph "$DATA/graph-eval.json" $flags \
        --out "$RUNS/$run/eval-rules/${ck%.pt}__${t}__${v}.json" || log "eval fallo: $run $ck $t $v"
    done
  done
}
# best.pt: los 4 tests x 2 variantes. Trayectoria (500/1000/1500): solo vistas + nuevas con copy-check, para acotar el tiempo.
for run in rules-pesos-v1 rules-ref-v1; do
  evalrun "$run" best.pt
done
evalrun router-125m-v1 best.pt  # control: sin reglas en train
for run in rules-pesos-v1 rules-ref-v1; do
  for ck in step-500.pt step-1000.pt step-1500.pt; do evalrun "$run" "$ck" "vistas nuevas" copy-check; done
done
log "listo"
