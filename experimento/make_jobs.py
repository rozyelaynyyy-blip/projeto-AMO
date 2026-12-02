#!/usr/bin/env python3
"""Gera a lista de configurações do experimento (uma por linha).

Formato da linha: <stream> <drift> <ir> <detector> <seed>

  python make_jobs.py --seeds 1-10 --out jobs.txt
"""

from __future__ import annotations

import argparse
import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cdcms_cil.detectors import DETECTORS  # noqa: E402

STREAMS = ["sea", "stagger", "agrawal"]
DRIFTS = ["abrupt", "gradual"]
IRS = [0.5, 0.2, 0.1]   # proporção da classe minoritária: 0,5:0,5 / 0,8:0,2 / 0,9:0,1


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--detectors", default=",".join(DETECTORS))
    ap.add_argument("--out", default="jobs.txt")
    a = ap.parse_args()
    dets = a.detectors.split(",")
    jobs = [f"{s} {d} {ir:g} {det} {seed}"
            for seed, s, d, ir, det in itertools.product(parse_seeds(a.seeds), STREAMS,
                                                         DRIFTS, IRS, dets)]
    # embaralha (com semente fixa) para misturar execuções leves e pesadas
    random.Random(0).shuffle(jobs)
    Path(a.out).write_text("\n".join(jobs) + "\n")
    print(f"{len(jobs)} configurações gravadas em {a.out}")


if __name__ == "__main__":
    main()
