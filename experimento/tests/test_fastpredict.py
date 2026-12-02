"""Confere que a previsão rápida é idêntica à do river."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdcms_cil.fastpredict import predict_proba  # noqa: E402
from cdcms_cil.model import _new_tree  # noqa: E402
from cdcms_cil.streams import make_stream  # noqa: E402


def check(name):
    s = make_stream(name, "abrupt", 0.2, 3, length=12_000)
    t = _new_tree()
    for i in range(10_000):
        t.learn_one(s.xs[i], int(s.y[i]), w=1.0 + (i % 3))
    for i in range(10_000, 12_000):
        a = predict_proba(t, s.xs[i])
        r = t.predict_proba_one(s.xs[i])
        b = (r.get(0, 0.0), r.get(1, 0.0))
        assert np.allclose(a, b, rtol=1e-12, atol=1e-15), (name, i, a, b)
    # previsão em pontos sintéticos (centros) também
    for i in range(200):
        x = s.vector_to_dict(s.vecs[i] * 0.7 + 0.1)
        r = t.predict_proba_one(x)
        assert np.allclose(predict_proba(t, x), (r.get(0, 0.0), r.get(1, 0.0)))


def test_all():
    for name in ("sea", "stagger", "agrawal"):
        check(name)


if __name__ == "__main__":
    test_all()
    print("ok: previsão rápida idêntica à do river")
