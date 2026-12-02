#!/usr/bin/env bash
# Job array do SLURM: cada tarefa executa CHUNK configurações de jobs.txt.
# Não chame diretamente; use cluster/submit.sh.
#
# Ajuste a partição (-p) para uma do cluster do CIn (veja com: sinfo -s).
#SBATCH --job-name=cdcms-drift
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
##SBATCH --partition=COLOQUE_A_PARTICAO_AQUI

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "nó: $(hostname)  tarefa: ${SLURM_ARRAY_TASK_ID}  início: $(date)"
.venv/bin/python run_experiment.py --jobs "${JOBS_FILE}" --index "${SLURM_ARRAY_TASK_ID}" \
    --chunk "${CHUNK}" --results "${RESULTS_DIR}"
echo "fim: $(date)"
