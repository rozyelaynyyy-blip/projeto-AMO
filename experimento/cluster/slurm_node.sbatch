#!/usr/bin/env bash
# Um job do SLURM que executa uma fatia da lista de configurações em paralelo,
# com run_local.py usando todos os CPUs alocados. Não chame diretamente; use
# cluster/submit.sh.
#
# No Apuana (CIn), a QOS da partição short-simple limita cada usuário a 4 jobs
# simultâneos e 48 CPUs. Por isso usamos 4 jobs com 12 CPUs cada, em vez de um
# job array com uma configuração por tarefa (que ficaria limitado a 4 CPUs).
#SBATCH --job-name=cdcms-drift
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "nó: $(hostname)  fatia: ${SHARD_FILE}  CPUs: ${SLURM_CPUS_PER_TASK}  início: $(date)"
.venv/bin/python run_local.py --jobs "${SHARD_FILE}" --workers "${SLURM_CPUS_PER_TASK}" \
    --results "${RESULTS_DIR}" --logs "logs/$(basename "${SHARD_FILE}" .txt)"
echo "fim: $(date)"
