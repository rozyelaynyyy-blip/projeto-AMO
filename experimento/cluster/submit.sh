#!/usr/bin/env bash
# Gera a lista de configurações, divide-a em fatias e submete um job por fatia.
#
#   bash cluster/submit.sh 1-10          # 10 sementes (1.080 execuções)
#
# Variáveis opcionais:
#   NJOBS      número de jobs (fatias), padrão 4  (limite da QOS do Apuana)
#   CPUS       CPUs por job, padrão 12            (4 x 12 = 48, limite da QOS)
#   MEM        memória por job, padrão 16G        (cada execução usa até ~0,6 GB)
#   PARTITION  partição, padrão short-simple      (veja outras com: sinfo -s)
#   RESULTS_DIR pasta dos resultados, padrão results
# Pode ser rodado de novo: execuções já concluídas em results/ são puladas.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=${1:-1-10}
NJOBS=${NJOBS:-4}
CPUS=${CPUS:-12}
MEM=${MEM:-16G}
PARTITION=${PARTITION:-short-simple}
RESULTS_DIR=${RESULTS_DIR:-results}
JOBS_FILE="jobs_s${SEEDS}.txt"

mkdir -p logs "$RESULTS_DIR" shards
.venv/bin/python make_jobs.py --seeds "$SEEDS" --out "$JOBS_FILE"
N=$(grep -c . "$JOBS_FILE")

# distribui as linhas em rodízio (a lista já vem embaralhada, o que equilibra a carga)
for ((k = 0; k < NJOBS; k++)); do
    awk -v n="$NJOBS" -v k="$k" 'NF && (NR - 1) % n == k' "$JOBS_FILE" > "shards/fatia_${k}.txt"
    sbatch --partition "$PARTITION" --cpus-per-task "$CPUS" --mem "$MEM" \
        --export=ALL,SHARD_FILE="shards/fatia_${k}.txt",RESULTS_DIR="$RESULTS_DIR" \
        cluster/slurm_node.sbatch
done
echo "$N configurações em $NJOBS jobs de $CPUS CPUs."
echo "Acompanhe com: squeue -u \$USER   |   progresso: ls $RESULTS_DIR/*.json | wc -l"
