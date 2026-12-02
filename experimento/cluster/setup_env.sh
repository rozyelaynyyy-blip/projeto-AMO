#!/usr/bin/env bash
# Cria o ambiente Python do experimento no cluster (rodar uma vez, no nó de login).
#
#   bash cluster/setup_env.sh
#
# Se o cluster usa "environment modules", carregue antes um Python >= 3.10,
# por exemplo:  module load python/3.12   (veja os nomes com: module avail python)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "precisa de Python >= 3.10"'
"$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python tests/test_fastpredict.py
echo "Ambiente pronto em $(pwd)/.venv"
