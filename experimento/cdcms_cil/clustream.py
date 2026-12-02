"""Parte on-line do CluStream, portada de ``Clustream.java`` /
``ClustreamKernel.java`` do repositório dos autores (MOA 2018.6).

Mantém no máximo ``max_kernels`` micro-clusters. Detalhes reproduzidos do
código original:

* os primeiros ``max_kernels`` exemplos formam um buffer; no exemplo seguinte,
  cada exemplo do buffer vira um micro-cluster (o exemplo que dispara a
  inicialização é descartado);
* raio = 1,8 x média dos desvios-padrão por dimensão; para um micro-cluster
  com um único ponto, o raio é a distância ao micro-cluster mais próximo;
* um micro-cluster "antigo" (carimbo de relevância anterior a
  ``timestamp - horizon``) é substituído; senão os dois mais próximos são
  fundidos.
"""

from __future__ import annotations

import math

import numpy as np

EPSILON = 0.00005
MIN_VARIANCE = 1e-50
RADIUS_FACTOR = 1.8


def _inverse_error(x: float) -> float:
    z = math.sqrt(math.pi) * x
    res = z / 2
    z2 = z * z
    zp = z * z2
    res += (1.0 / 24) * zp
    zp *= z2
    res += (7.0 / 960) * zp
    zp *= z2
    res += (127 * zp) / 80640
    zp *= z2
    res += (4369 * zp) / 11612160
    zp *= z2
    res += (34807 * zp) / 364953600
    zp *= z2
    res += (20036983 * zp) / 797058662400
    return res


class CluStream:
    __slots__ = ("m", "horizon", "timestamp", "initialized", "buffer", "N", "LS", "SS",
                 "LST", "SST")

    def __init__(self, max_kernels: int = 10, horizon: int = 1000):
        self.m = max_kernels
        self.horizon = horizon
        self.reset()

    def reset(self):
        self.timestamp = -1
        self.initialized = False
        self.buffer = []
        self.N = self.LS = self.SS = self.LST = self.SST = None

    # ------------------------------------------------------------------
    def _new_kernel(self, i, x, ts):
        self.N[i] = 1.0
        self.LS[i] = x
        self.SS[i] = x * x
        self.LST[i] = ts
        self.SST[i] = ts * ts

    def _relevance(self, i):
        n = self.N[i]
        mu = self.LST[i] / n
        if n < 2 * self.m:
            return mu
        sigma = math.sqrt(max(self.SST[i] / n - mu * mu, 0.0))
        z = self.m / (2 * n)
        return mu + sigma * math.sqrt(2) * _inverse_error(2 * z - 1)

    def learn(self, x: np.ndarray):
        self.timestamp += 1
        ts = float(self.timestamp)
        if not self.initialized:
            if len(self.buffer) < self.m:
                self.buffer.append(np.array(x, dtype=float))
                return
            d = len(x)
            self.N = np.zeros(self.m)
            self.LS = np.zeros((self.m, d))
            self.SS = np.zeros((self.m, d))
            self.LST = np.zeros(self.m)
            self.SST = np.zeros(self.m)
            for i, b in enumerate(self.buffer):
                self._new_kernel(i, b, ts)
            self.buffer = []
            self.initialized = True
            return

        centers = self.LS / self.N[:, None]
        dists = np.sqrt(((centers - x) ** 2).sum(axis=1))
        c = int(np.argmin(dists))
        min_dist = dists[c]
        if self.N[c] == 1:
            others = np.sqrt(((centers - centers[c]) ** 2).sum(axis=1))
            others[c] = np.inf
            radius = float(others.min())
        else:
            var = self.SS[c] / self.N[c] - (self.LS[c] / self.N[c]) ** 2
            var = np.where((var <= 0.0) & (var > -EPSILON), MIN_VARIANCE, var)
            radius = float(np.sqrt(np.maximum(var, 0.0)).mean()) * RADIUS_FACTOR
        if min_dist < radius:
            self.N[c] += 1
            self.LST[c] += ts
            self.SST[c] += ts * ts
            self.LS[c] += x
            self.SS[c] += x * x
            return

        threshold = ts - self.horizon
        for i in range(self.m):
            if self._relevance(i) < threshold:
                self._new_kernel(i, x, ts)
                return

        # funde os dois micro-clusters mais próximos
        diff = centers[:, None, :] - centers[None, :, :]
        pd = np.sqrt((diff ** 2).sum(axis=2))
        pd[np.tril_indices(self.m)] = np.inf
        a, b = np.unravel_index(int(np.argmin(pd)), pd.shape)
        self.N[a] += self.N[b]
        self.LST[a] += self.LST[b]
        self.SST[a] += self.SST[b]
        self.LS[a] += self.LS[b]
        self.SS[a] += self.SS[b]
        self._new_kernel(b, x, ts)

    def n_microclusters(self) -> int:
        return self.m if self.initialized else 0

    def centers(self) -> np.ndarray:
        if not self.initialized:
            return np.zeros((0, 0))
        return self.LS / self.N[:, None]
