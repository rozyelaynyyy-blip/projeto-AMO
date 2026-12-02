"""CDCMS.CIL em Python.

Porte de ``CDCMS_CIL_GMean_OSUS.java`` (Chiu & Minku, 2025) na variante
CDCMS.CIL^GMean_OS: membros ponderados pelo G-Mean com decaimento temporal e
sobreamostragem (OS) do comitê principal. A ordem das operações em cada passo
segue o método ``trainOnInstanceImpl`` do original.

Componentes:
* NL: comitê principal (novo conceito), ponderado pelo G-Mean, treinado com OS;
* OL: comitê antigo, guardado no momento do drift (não é mais treinado);
* NH: comitê auxiliar heterogêneo, com um representante de cada grupo da
  memória (não é treinado; os votos dos membros não são ponderados);
* memória (repositório) de até ``ensemble_size * repo_multiple`` modelos;
* cada modelo tem dois CluStream (um por classe) que resumem os exemplos de
  treino; os centros formam o "projection set" usado para comparar modelos.

Detalhes do original reproduzidos de propósito:
* ``copy()`` de um modelo copia a árvore, mas COMPARTILHA os CluStream
  (em Java, ``descriptors.clone()`` copia só o array);
* o candidato é treinado sem os pesos de OS;
* o detector recebe o erro do NL antes de qualquer reorganização.
"""

from __future__ import annotations

import pickle
import time

import numpy as np
from river.tree import HoeffdingTreeClassifier

from .clustream import CluStream
from .fastpredict import predict_proba
from .em import em_cluster

NORMAL, OUTCONTROL = 0, 1


def _new_tree():
    # MOA: trees.HoeffdingTree -l NB  (grace 200, delta 1e-7, tau 0.05)
    return HoeffdingTreeClassifier(leaf_prediction="nb", grace_period=200,
                                   delta=1e-7, tau=0.05)


def _proba_vec(tree, x):
    return np.array(predict_proba(tree, x), dtype=float)


def _argmax(v):
    # Utils.maxIndex do MOA: em empate, o menor índice; vetor vazio -> 0
    if v.size == 0:
        return 0
    return int(np.argmax(v))


class Learner:
    """ClassifierWithInfo: árvore + 2 CluStream + G-Mean com decaimento."""

    __slots__ = ("tree", "desc", "label", "est", "b", "alpha", "seen", "uid")
    _counter = 0

    def __init__(self, alpha, max_kernels, horizon, tree=None, desc=None):
        self.tree = tree if tree is not None else _new_tree()
        self.desc = desc if desc is not None else [CluStream(max_kernels, horizon),
                                                    CluStream(max_kernels, horizon)]
        self.alpha = alpha
        self.label = -1
        self.est = [0.0, 0.0]
        self.b = [0.0, 0.0]
        self.seen = 0.0
        Learner._counter += 1
        self.uid = Learner._counter

    def copy(self):
        c = Learner(self.alpha, 0, 0, tree=pickle.loads(pickle.dumps(self.tree, -1)),
                    desc=list(self.desc))  # CluStream compartilhados, como no Java
        c.label = self.label
        c.est = list(self.est)
        c.b = list(self.b)
        c.seen = self.seen
        return c

    def reset_learning(self, max_kernels, horizon):
        self.tree = _new_tree()
        for d in self.desc:
            d.reset()
        self.label = -1
        self.reset_gmean()
        self.seen = 0.0

    def reset_gmean(self):
        self.est = [0.0, 0.0]
        self.b = [0.0, 0.0]

    def gmean(self):
        r0 = self.est[0] / self.b[0] if self.b[0] > 0 else 0.0
        r1 = self.est[1] / self.b[1] if self.b[1] > 0 else 0.0
        return (r0 * r1) ** 0.5

    def update_gmean(self, correct: bool, y: int):
        self.est[y] = self.alpha * self.est[y] + (1.0 if correct else 0.0)
        self.b[y] = self.alpha * self.b[y] + 1.0

    def train(self, x, vec, y, w=1.0):
        self.tree.learn_one(x, y, w=w)
        self.seen += w
        self.desc[y].learn(vec)

    def n_desc(self, cls):
        return self.desc[cls].n_microclusters()


class Ensemble:
    """EnsembleWithInfo."""

    def __init__(self, owner, alpha, theta, weighted):
        self.owner = owner
        self.members: list[Learner] = []
        self.alpha = alpha
        self.theta = theta
        self.weighted = weighted
        self.est = [0.0, 0.0]
        self.b = [0.0, 0.0]
        self.size_est = None
        self.size_b = None

    def clone_shallow(self):
        e = Ensemble(self.owner, self.alpha, self.theta, self.weighted)
        e.members = list(self.members)
        e.est, e.b = list(self.est), list(self.b)
        e.size_est = None if self.size_est is None else list(self.size_est)
        e.size_b = None if self.size_b is None else list(self.size_b)
        return e

    def __len__(self):
        return len(self.members)

    def add(self, learner: Learner):
        self.members.append(learner.copy())

    def clear(self):
        self.members.clear()
        self.est = [0.0, 0.0]
        self.b = [0.0, 0.0]

    def remove_worst(self):
        worst = min(self.members, key=lambda m: m.gmean())
        self.members.remove(worst)
        return worst

    def votes(self, i):
        total = sum(m.gmean() for m in self.members)
        combined = np.zeros(2)
        for m in self.members:
            g = m.gmean()
            if g > 0.0:
                v = self.owner.proba(m, i)
                s = v.sum()
                if s > 0.0:
                    v = v / s
                    if self.weighted:
                        v = v * (g / total)
                    combined += v
        return combined

    def gmean(self):
        r0 = self.est[0] / self.b[0] if self.b[0] > 0 else 0.0
        r1 = self.est[1] / self.b[1] if self.b[1] > 0 else 0.0
        return (r0 * r1) ** 0.5

    def reset_gmean(self):
        self.est = [0.0, 0.0]
        self.b = [0.0, 0.0]
        for m in self.members:
            m.reset_gmean()

    def update_gmean(self, i, y):
        pred = _argmax(self.votes(i))
        self.est[y] = self.alpha * self.est[y] + (1.0 if pred == y else 0.0)
        self.b[y] = self.alpha * self.b[y] + 1.0
        for m in self.members:
            m.update_gmean(self.owner.predict(m, i) == y, y)

    # ----- sobreamostragem (OS) ------------------------------------------
    def _class_size(self, c):
        return self.size_est[c] / self.size_b[c] if self.size_b[c] > 0 else 0.0

    def train(self, i, x, vec, y):
        if self.size_est is None:
            self.size_est = [0.5, 0.5]
            self.size_b = [0.5, 0.5]
        for c in (0, 1):
            self.size_est[c] = self.theta * self.size_est[c] + (1.0 if c == y else 0.0)
            self.size_b[c] = self.theta * self.size_b[c] + 1.0
        maj = 1 if self._class_size(1) > self._class_size(0) else 0
        w = self._class_size(maj) / self._class_size(y)
        for m in self.members:
            m.train(x, vec, y, w)


class CDCMSCIL:
    def __init__(self, stream, detector, seed=1, ensemble_size=10, repo_multiple=10,
                 b=500, alpha=0.999, theta=0.99, similarity=0.8, max_kernels=10,
                 horizon=1000):
        self.stream = stream
        self.detector = detector
        self.rng = np.random.default_rng(seed)
        self.k = ensemble_size
        self.repo_multiple = repo_multiple
        self.max_repo = ensemble_size * repo_multiple
        self.b = b
        self.alpha = alpha
        self.theta = theta
        self.similarity = -similarity  # o original multiplica por -1
        self.max_kernels = max_kernels
        self.horizon = horizon

        self.NL = Ensemble(self, alpha, theta, True)
        self.NL.members.append(self._new_learner())
        self.OL = None
        self.NH = None
        self.candidate = self._new_learner()
        self.repo: list[Learner] = []
        self.after_drift = 0
        self.changes = 0
        self.level = NORMAL
        self.prev_level = NORMAL
        self.trained = 0

        self._cache = {}
        self._cache_i = -1
        # registro de eventos para a análise
        self.alarms = []
        self.events = {"nh_formed": 0, "nh_sizes": [], "n_clusters_drift": [],
                       "recoveries": 0, "recovered_models": [],
                       "clustering_failures": 0, "clustering_seconds": 0.0}

    # ------------------------------------------------------------------
    def _new_learner(self):
        return Learner(self.alpha, self.max_kernels, self.horizon)

    def _start_step(self, i):
        if self._cache_i != i:
            self._cache = {}
            self._cache_i = i

    def proba(self, m: Learner, i):
        key = m.uid
        v = self._cache.get(key)
        if v is None:
            v = _proba_vec(m.tree, self.stream.xs[i])
            self._cache[key] = v
        return v

    def predict(self, m: Learner, i):
        return _argmax(self.proba(m, i))

    # ------------------------------------------------------------------
    def predict_one(self, i):
        """getVotesForInstance: previsão final do sistema."""
        self._start_step(i)
        g_nl = self.NL.gmean()
        g_ol = self.OL.gmean() if self.OL is not None else 0.0
        g_nh = self.NH.gmean() if self.NH is not None else 0.0
        total = g_nl + g_ol + g_nh
        combine = (self.level == OUTCONTROL) or (
            self.OL is not None and self.NH is not None and g_nl < g_ol and g_nl < g_nh)
        if not combine:
            return _argmax(self.NL.votes(i))
        combined = np.zeros(2)
        for ens, g in ((self.OL, g_ol), (self.NH, g_nh), (self.NL, g_nl)):
            if ens is not None and g > 0.0:
                v = ens.votes(i)
                s = v.sum()
                if s > 0.0:
                    combined += v / s * (g / total)
        return _argmax(combined)

    # ----- projection set --------------------------------------------------
    def _most_num_desc(self, learners):
        sizes = [l.n_desc(c) for l in learners for c in (0, 1)]
        return max(sizes) if sizes else 0

    def _centres(self, learner, cls, target):
        centres = learner.desc[cls].centers()
        n = len(centres)
        cur = [(centres[j], cls) for j in range(n)]
        out = []
        k = target // n
        if k >= 1:
            for _ in range(k):
                out.extend(cur)
        j = 0
        while len(out) < target:
            if self.rng.random() < 0.5:
                out.append(cur[j % n])
            j += 1
        return out

    def _merged(self, learners, target):
        merged = []
        for l in learners:
            for c in (0, 1):
                if l.n_desc(c) > 0:
                    merged.extend(self._centres(l, c, target))
        return [(self.stream.vector_to_dict(v), c) for v, c in merged]

    @staticmethod
    def _correctness(learner, merged):
        out = np.empty(len(merged))
        for j, (x, c) in enumerate(merged):
            out[j] = 1.0 if _argmax(_proba_vec(learner.tree, x)) == c else 0.0
        return out

    def _q_stat(self, a: Learner, b: Learner):
        batch = self._merged([a, b], self._most_num_desc([a, b]))
        if not batch:
            return float("nan")
        ca = self._correctness(a, batch).astype(bool)
        cb = self._correctness(b, batch).astype(bool)
        tt = float(np.sum(ca & cb))
        ff = float(np.sum(~ca & ~cb))
        tf = float(np.sum(ca & ~cb))
        ft = float(np.sum(~ca & cb))
        num, den = tt * ff - ft * tf, tt * ff + ft * tf
        if den == 0:
            return float("nan") if num == 0 else (np.inf if num > 0 else -np.inf)
        return num / den

    def _most_similar(self, target: Learner):
        if not self.repo:
            return -1
        q = [self._q_stat(target, r) for r in self.repo]
        best = -1
        for i, v in enumerate(q):
            if not np.isnan(v):
                best = i
                break
        if best == -1:
            return -1
        for i in range(best + 1, len(q)):
            if np.isnan(q[i]):
                continue
            if q[i] > q[best]:
                best = i
            elif q[i] == q[best] and self.repo[i].seen < self.repo[best].seen:
                best = i
        return best if q[best] >= self.similarity else -1

    def _cluster_models(self, learners):
        """Agrupa modelos pelo acerto no projection set. Devolve nº de grupos ou None."""
        t0 = time.perf_counter()
        try:
            target = self._most_num_desc(self.repo)
            merged = self._merged(self.repo, target)
            rows = np.array([self._correctness(l, merged) for l in learners])
            labels, k = em_cluster(rows)
        except Exception:
            self.events["clustering_failures"] += 1
            self.events["clustering_seconds"] += time.perf_counter() - t0
            return None
        for l, lab in zip(learners, labels):
            l.label = int(lab)
        self.events["clustering_seconds"] += time.perf_counter() - t0
        return k

    # ------------------------------------------------------------------
    def learn_one(self, i):
        self._start_step(i)
        x, vec, y = self.stream.xs[i], self.stream.vecs[i], int(self.stream.y[i])
        self.after_drift += 1

        err = 0 if _argmax(self.NL.votes(i)) == y else 1
        change = self.detector.update(err, y)
        self.level = OUTCONTROL if change else NORMAL

        if self.level == NORMAL:
            if self.after_drift == self.b and self.changes > 0 and len(self.repo) > 0:
                self._recover()
            elif self.after_drift % self.b == 0 and self.trained > 0:
                self._periodic_replacement()
            else:
                self.candidate.update_gmean(self.predict(self.candidate, i) == y, y)
                self.candidate.train(x, vec, y)
            self.prev_level = NORMAL
        else:
            self.alarms.append(i)
            self._handle_drift()

        if self.OL is not None:
            self.OL.update_gmean(i, y)
        if self.NH is not None:
            self.NH.update_gmean(i, y)
        self.NL.update_gmean(i, y)
        self.NL.train(i, x, vec, y)
        self.trained += 1

    def _recover(self):
        new_model = self.NL.members[0]
        k = self._cluster_models(self.repo + [new_model])
        if k is None:
            return
        target = new_model.label
        before = len(self.NL)
        for l in sorted(self.repo, key=lambda m: m.seen):
            if len(self.NL) >= self.k:
                break
            if l.label == target:
                self.NL.add(l)
        self.events["recoveries"] += 1
        self.events["recovered_models"].append(len(self.NL) - before)

    def _periodic_replacement(self):
        if len(self.NL) >= self.k:
            worst = self.NL.remove_worst()
            if len(self.repo) >= self.max_repo:
                idx = self._most_similar(worst)
                if idx > -1 and worst.seen > self.repo[idx].seen:
                    self.repo.pop(idx)
                    worst.reset_gmean()
                    self.repo.append(worst)
            else:
                worst.reset_gmean()
                self.repo.append(worst)
        self.NL.add(self.candidate)
        self.candidate = self._new_learner()

    def _handle_drift(self):
        self.OL = self.NL.clone_shallow()
        add_flags = []
        temp_max = self.max_repo
        for m in self.NL.members:
            if len(self.repo) < temp_max:
                add_flags.append(True)
                temp_max -= 1
                continue
            idx = self._most_similar(m)
            if idx > -1 and m.seen > self.repo[idx].seen:
                self.repo.pop(idx)
                add_flags.append(True)
            else:
                add_flags.append(False)
        for m, flag in zip(self.NL.members, add_flags):
            if flag:
                c = m.copy()
                c.reset_gmean()
                self.repo.append(c)
        self.NL.clear()

        self.NH = Ensemble(self, self.alpha, self.theta, False)
        if self.prev_level == NORMAL and len(self.repo) > 1:
            self.candidate.reset_learning(self.max_kernels, self.horizon)
            k = self._cluster_models(self.repo)
            if k is not None:
                self.events["n_clusters_drift"].append(int(k))
                if k > 1:
                    srt = sorted(self.repo, key=lambda m: m.seen)
                    i, kk = 0, k
                    while i < len(srt) and kk > 0:
                        if srt[i].label == kk - 1:
                            self.NH.add(srt[i])
                            i = 0
                            kk -= 1
                        if i == len(srt) - 1:
                            i = 0
                            kk -= 1
                        i += 1
                else:
                    for i in range(0, len(self.repo), self.repo_multiple):
                        if len(self.NH) >= self.k:
                            break
                        self.NH.add(self.repo[i])
            if len(self.NH) > 0:
                self.events["nh_formed"] += 1
                self.events["nh_sizes"].append(len(self.NH))

        self.NL = Ensemble(self, self.alpha, self.theta, True)
        self.NL.add(self.candidate)
        self.candidate = self._new_learner()
        self.NH.reset_gmean()
        self.NL.reset_gmean()
        self.OL.reset_gmean()
        self.after_drift = 0
        self.prev_level = OUTCONTROL
        self.changes += 1
