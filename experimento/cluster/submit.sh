#!/usr/bin/env bash
# Gera a lista de configurações e submete o job array.
#
#   bash cluster/submit.sh 1-10          # 10 sementes (1.080 execuções)
#   bash cluster/submit.sh 1-30          # 30 sementes (3.240 execuções)
#
# Variáveis opcionais: CHUNK (configs por tarefa, padrão 2), MAX_PARALLEL
# (tarefas simultâneas, padrão 100), PARTITION, RESULTS_DIR.
# Pode ser rodado de novo: execuções já concluídas em results/ são puladas.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${1:-1-10}
CHUNK=${CHUNK:-2}
MAX_PARALLEL=${MAX_PARALLEL:-100}
RESULTS_DIR=${RESULTS_DIR:-results}
JOBS_FILE="jobs_s${SEEDS}.txt"

mkdir -p logs "$RESULTS_DIR"
.venv/bin/python make_jobs.py --seeds "$SEEDS" --out "$JOBS_FILE"
N=$(grep -c . "$JOBS_FILE")
TASKS=$(( (N + CHUNK - 1) / CHUNK ))

EXTRA=()
if [[ -n "${PARTITION:-}" ]]; then EXTRA+=(--partition "$PARTITION"); fi

sbatch "${EXTRA[@]}" --array="0-$((TASKS - 1))%${MAX_PARALLEL}" \
    --export=ALL,JOBS_FILE="$JOBS_FILE",CHUNK="$CHUNK",RESULTS_DIR="$RESULTS_DIR" \
    cluster/slurm_array.sbatch
echo "$N configurações em $TASKS tarefas (até $MAX_PARALLEL simultâneas)."
echo "Acompanhe com: squeue -u \$USER   |   progresso: ls $RESULTS_DIR/*.json | wc -l"
