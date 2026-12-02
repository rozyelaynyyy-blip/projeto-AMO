#!/usr/bin/env bash
# Cria o ambiente Python do experimento no cluster (rodar uma vez, no nó de login).
#
#   bash cluster/setup_env.sh
#
# O experimento usa Python 3.12 (as versões de scipy e matplotlib do
# requirements.txt exigem >= 3.11). Se o Python do sistema for mais antigo, como
# o 3.10 do Apuana (CIn), o script instala o "uv" na pasta do usuário e, com ele,
# o Python 3.12.3, sem precisar de permissão de administrador. Para usar outro
# Python, defina PYTHON=/caminho/do/python.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
    echo "Python do sistema é $("$PY" --version 2>&1); instalando Python 3.12.3 com uv..."
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null || python3 -m pip install --user --quiet uv
    uv python install 3.12.3
    PY=$(uv python find 3.12.3)
fi
echo "Usando $("$PY" --version) em $PY"

"$PY" -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt
.venv/bin/python tests/test_fastpredict.py
echo "Ambiente pronto em $(pwd)/.venv"
