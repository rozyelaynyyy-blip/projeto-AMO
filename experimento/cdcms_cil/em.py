"""Agrupamento EM com escolha do número de grupos por validação cruzada.

Reproduz o procedimento do ``weka.clusterers.EM`` com ``-N -1 -X 10``
usado pelo CDCMS.CIL: começa com 1 grupo e aumenta enquanto a
log-verossimilhança média de validação cruzada (10 partições) melhorar.
O modelo de mistura é o ``GaussianMixture`` do scikit-learn com covariância
diagonal (o EM do Weka também modela cada atributo numérico por uma normal
independente).
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

SEED = 100          # -S 100
MAX_ITER = 100      # -I 100
TOL = 1e-6          # -ll-iter 1e-6
REG_COVAR = 1e-6    # -M 1e-6 (desvio mínimo)
FOLDS = 10          # -X 10


def _fit(X, k):
    gm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=REG_COVAR,
                         max_iter=MAX_ITER, tol=TOL, random_state=SEED, n_init=1,
                         init_params="kmeans")
    gm.fit(X)
    return gm


def em_cluster(X: np.ndarray):
    """Devolve (rótulos, número de grupos). Lança ValueError se não for possível."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    if n == 0 or X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("dados vazios para o EM")
    if n == 1:
        return np.zeros(1, dtype=int), 1

    folds = min(FOLDS, n)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    parts = np.array_split(perm, folds)

    best_ll = -np.inf
    k = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        while True:
            lls = []
            stop = False
            for f in range(folds):
                test = parts[f]
                train = np.concatenate([parts[g] for g in range(folds) if g != f])
                if k > len(train):
                    stop = True
                    break
                try:
                    gm = _fit(X[train], k)
                    lls.append(float(gm.score(X[test])))
                except Exception:
                    lls.append(-np.inf)
            if stop:
                break
            ll = float(np.mean(lls))
            if ll > best_ll:
                best_ll = ll
                k += 1
            else:
                break
        k_final = max(1, k - 1)
        gm = _fit(X, k_final)
        labels = gm.predict(X)
    return labels.astype(int), k_final
