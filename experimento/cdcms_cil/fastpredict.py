"""Previsão rápida para a ``HoeffdingTreeClassifier`` do river.

Faz exatamente as mesmas contas de ``river.tree.utils.do_naive_bayes_prediction``
(log-prior + log-verossimilhanças, ignorando termos com probabilidade zero,
seguido de log-sum-exp), mas lê diretamente as estatísticas das folhas, sem as
várias chamadas de função por atributo. O teste ``tests/test_fastpredict.py``
confere que o resultado é idêntico ao do river.
"""

from __future__ import annotations

import math

from river.tree.nodes.branch import DTBranch
from river.tree.nodes.htc_nodes import LeafNaiveBayes
from river.tree.splitter.gaussian_splitter import GaussianSplitter
from river.tree.splitter.nominal_splitter_classif import NominalSplitterClassif

_TAU = math.tau


def _nb(x, stats, splitters):
    total = sum(stats.values())
    if not stats or total == 0:
        return {}
    votes = {}
    for c, cw in stats.items():
        if cw <= 0:
            votes[c] = 0.0
            continue
        ll = math.log(cw / total)
        for att, obs in splitters.items():
            if att not in x:
                continue
            v = x[att]
            if type(obs) is GaussianSplitter:
                g = obs._att_dist_per_class.get(c)
                if g is None:
                    continue
                var_ = g._var
                n = var_.mean.n
                if n > var_.ddof:
                    var = var_._S / (n - var_.ddof)
                else:
                    continue
                if not var:
                    continue
                try:
                    p = math.exp((v - var_.mean._mean) ** 2 / (-2 * var)) / math.sqrt(_TAU * var)
                except (ValueError, OverflowError):
                    continue
            elif type(obs) is NominalSplitterClassif:
                dist = obs._att_dist_per_class[c]
                cnt = dist.get(v)
                if cnt is None:
                    continue
                s = sum(dist.values())
                if s == 0:
                    continue
                p = cnt / s
            else:  # pragma: no cover - outro tipo de splitter
                p = obs.cond_proba(v, c)
            if p > 0:
                ll += math.log(p)
        votes[c] = ll
    mx = max(votes.values())
    lse = mx + math.log(sum(math.exp(lv - mx) for lv in votes.values()))
    return {c: math.exp(lv - lse) for c, lv in votes.items()}


def predict_proba(tree, x):
    """Equivalente a ``tree.predict_proba_one(x)`` (classes 0 e 1) -> (p0, p1)."""
    root = tree._root
    if root is None:
        return 0.0, 0.0
    leaf = root.traverse(x, until_leaf=True) if isinstance(root, DTBranch) else root
    if type(leaf) is LeafNaiveBayes and leaf.is_active() and leaf.total_weight >= tree.nb_threshold:
        d = _nb(x, leaf.stats, leaf.splitters)
    else:
        d = leaf.prediction(x, tree=tree)
    return d.get(0, 0.0), d.get(1, 0.0)
