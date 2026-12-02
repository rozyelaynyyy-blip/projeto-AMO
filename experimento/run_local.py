#!/usr/bin/env python3
"""Executa uma lista de configurações em paralelo numa única máquina.

Útil para o piloto local ou para um nó do cluster sem SLURM.

  python run_local.py --jobs jobs.txt --workers 8
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--logs", default=str(HERE / "logs"))
    a = ap.parse_args()

    lines = [l for l in Path(a.jobs).read_text().splitlines() if l.strip()]
    Path(a.logs).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def work(idx):
        log = Path(a.logs) / f"local_{idx:05d}.log"
        with open(log, "w") as f:
            p = subprocess.run([sys.executable, str(HERE / "run_experiment.py"), "--jobs", a.jobs,
                                "--index", str(idx), "--results", a.results],
                               stdout=f, stderr=subprocess.STDOUT, env=env)
        return idx, p.returncode

    done = failed = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, i) for i in range(len(lines))]
        for fut in as_completed(futs):
            idx, rc = fut.result()
            done += 1
            failed += rc != 0
            print(f"[{done}/{len(lines)}] {lines[idx]}  {'ERRO' if rc else 'ok'}", flush=True)
    print(f"fim: {done - failed} ok, {failed} com erro")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
