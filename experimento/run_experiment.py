#!/usr/bin/env python3
"""Executa o experimento (uma ou várias configurações).

Exemplos:
  # uma configuração
  python run_experiment.py --stream sea --drift abrupt --ir 0.1 --detector adwin --seed 1

  # a i-ésima linha de um arquivo de tarefas (usado pelo SLURM)
  python run_experiment.py --jobs jobs.txt --index 17

  # um bloco de linhas (várias tarefas por job do SLURM)
  python run_experiment.py --jobs jobs.txt --index 3 --chunk 10

Cada execução grava um JSON em results/. Execuções já concluídas são puladas,
então o script pode ser reiniciado sem perder trabalho.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cdcms_cil.evaluation import run  # noqa: E402


def out_path(results_dir, stream, drift, ir, detector, seed):
    return Path(results_dir) / f"{stream}_{drift}_ir{ir:g}_{detector}_s{seed}.json"


def run_one(stream, drift, ir, detector, seed, results_dir, length=None, progress=False):
    path = out_path(results_dir, stream, drift, ir, detector, seed)
    if path.exists():
        print(f"[pula] {path.name} já existe", flush=True)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[inicia] {path.name}", flush=True)
    res = run(stream, drift, ir, detector, seed, length=length, progress=progress)
    res["host"] = platform.node()
    res["python"] = platform.python_version()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, path)
    s = res["summary"]
    print(f"[ok] {path.name}  G-Mean={s['gmean']:.4f}  alarmes={s['n_alarms']}  "
          f"{time.time() - t0:.0f}s", flush=True)
    return path


def parse_job(line):
    stream, drift, ir, detector, seed = line.split()
    return stream, drift, float(ir), detector, int(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", choices=["sea", "stagger", "agrawal"])
    ap.add_argument("--drift", choices=["abrupt", "gradual"])
    ap.add_argument("--ir", type=float, help="proporção da classe minoritária (0.5, 0.2, 0.1)")
    ap.add_argument("--detector")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", help="arquivo com uma configuração por linha")
    ap.add_argument("--index", type=int, help="índice (base 0) da linha ou do bloco")
    ap.add_argument("--chunk", type=int, default=1, help="linhas por índice")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--length", type=int, default=None, help="prefixo do stream (testes)")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args()

    if a.jobs:
        lines = [l for l in Path(a.jobs).read_text().splitlines() if l.strip()]
        idx = a.index
        if idx is None:
            idx = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        todo = lines[idx * a.chunk:(idx + 1) * a.chunk]
        failed = 0
        for line in todo:
            try:
                run_one(*parse_job(line), a.results, a.length, a.progress)
            except Exception:
                failed += 1
                print(f"[erro] {line}", flush=True)
                traceback.print_exc()
        sys.exit(1 if failed else 0)

    if not all([a.stream, a.drift, a.ir, a.detector]):
        ap.error("informe --stream, --drift, --ir e --detector, ou --jobs")
    run_one(a.stream, a.drift, a.ir, a.detector, a.seed, a.results, a.length, a.progress)


if __name__ == "__main__":
    main()
