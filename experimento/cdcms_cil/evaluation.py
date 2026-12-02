"""Avaliação prequencial (test-then-train) e métricas de detecção."""

from __future__ import annotations

import time

import numpy as np

from .detectors import make_detector
from .model import CDCMSCIL
from .streams import make_stream

FADING = 0.999
SAMPLE_EVERY = 500


def run(stream_name, drift_type, minority_ratio, detector_name, seed, length=None,
        progress=False):
    t0 = time.perf_counter()
    stream = make_stream(stream_name, drift_type, minority_ratio, seed, length=length)
    t_gen = time.perf_counter() - t0

    model = CDCMSCIL(stream, make_detector(detector_name), seed=seed)
    est = [0.0, 0.0]
    b = [0.0, 0.0]
    series = {"t": [], "gmean": [], "recall0": [], "recall1": []}
    n = len(stream)
    t1 = time.perf_counter()
    for i in range(n):
        y = int(stream.y[i])
        pred = model.predict_one(i)
        est[y] = FADING * est[y] + (1.0 if pred == y else 0.0)
        b[y] = FADING * b[y] + 1.0
        model.learn_one(i)
        if (i + 1) % SAMPLE_EVERY == 0:
            r0 = est[0] / b[0] if b[0] > 0 else 0.0
            r1 = est[1] / b[1] if b[1] > 0 else 0.0
            series["t"].append(i + 1)
            series["recall0"].append(r0)
            series["recall1"].append(r1)
            series["gmean"].append((r0 * r1) ** 0.5)
        if progress and (i + 1) % 10_000 == 0:
            el = time.perf_counter() - t1
            print(f"  {i + 1}/{n}  {el:.0f}s  alarmes={len(model.alarms)}", flush=True)
    t_run = time.perf_counter() - t1

    return {
        "config": {"stream": stream_name, "drift": drift_type,
                   "minority_ratio": minority_ratio, "detector": detector_name,
                   "seed": seed, "length": n},
        "summary": {
            "gmean": float(np.mean(series["gmean"])) if series["gmean"] else None,
            "recall0": float(np.mean(series["recall0"])) if series["recall0"] else None,
            "recall1": float(np.mean(series["recall1"])) if series["recall1"] else None,
            "n_alarms": len(model.alarms),
        },
        "series": series,
        "alarms": model.alarms,
        "drift_points": stream.drift_points,
        "drift_width": stream.drift_width,
        "events": model.events,
        "minority_share": float(stream.y.mean()),
        "seconds": {"generation": t_gen, "run": t_run},
    }


def detection_metrics(alarms, drift_points, drift_width, n, tolerance=5_000):
    """Compara alarmes com os pontos de drift conhecidos.

    Uma detecção é verdadeira se for o PRIMEIRO alarme dentro da janela
    [p - w/2, p + w/2 + tolerância] do drift p. Qualquer outro alarme é falso
    (inclusive alarmes repetidos dentro da mesma janela, pois cada um
    reinicia o comitê).
    """
    alarms = sorted(alarms)
    used = set()
    delays = []
    detected = 0
    for p in drift_points:
        lo = p - drift_width / 2
        hi = p + drift_width / 2 + tolerance
        hits = [a for a in alarms if lo <= a <= hi and a not in used]
        if hits:
            detected += 1
            used.add(hits[0])
            delays.append(hits[0] - p)
    false_alarms = len(alarms) - len(used)
    return {
        "detected": detected,
        "missed": len(drift_points) - detected,
        "missed_rate": (len(drift_points) - detected) / len(drift_points) if drift_points else 0.0,
        "false_alarms": false_alarms,
        "false_alarms_per_1000": 1000.0 * false_alarms / n,
        "mean_delay": float(np.mean(delays)) if delays else None,
    }
