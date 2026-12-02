"""Detectores de drift com uma interface comum.

Todos recebem, a cada exemplo, o erro do comitê principal (0 = acerto,
1 = erro) e a classe verdadeira, e devolvem ``True`` quando sinalizam drift.

* ``adwin``  : detector padrão da implementação original do CDCMS.CIL
               (``ADWINChangeDetector`` do MOA). Como no MOA, só sinaliza
               quando a estimativa de erro AUMENTA.
* ``ddm``    : Gama et al. (2004), via ``river``.
* ``hddm_a`` : Frías-Blanco et al. (2015), teste A, unilateral, via ``river``.
* ``hddm_w`` : Frías-Blanco et al. (2015), teste W, unilateral, via ``river``.
* ``ddm_oci``: Wang et al. (2013), portado linha a linha de ``DDM_OCI.java``
               do repositório dos autores: monitora o recall da classe
               minoritária com decaimento temporal.
* ``none``   : nunca sinaliza drift (ablação).
"""

from __future__ import annotations

import math

from river import drift


class BaseDetector:
    name = "base"

    def update(self, error: int, y: int) -> bool:  # pragma: no cover
        raise NotImplementedError


class NoDetector(BaseDetector):
    name = "none"

    def update(self, error, y):
        return False


class ADWINDetector(BaseDetector):
    name = "adwin"

    def __init__(self, delta: float = 0.002):
        self.adwin = drift.ADWIN(delta=delta)

    def update(self, error, y):
        before = self.adwin.estimation
        self.adwin.update(float(error))
        return bool(self.adwin.drift_detected and self.adwin.estimation > before)


class RiverBinaryDetector(BaseDetector):
    def __init__(self, name, detector):
        self.name = name
        self.det = detector

    def update(self, error, y):
        self.det.update(bool(error))
        return bool(self.det.drift_detected)


class DDMOCIDetector(BaseDetector):
    """Porte de ``DDM_OCI.java`` (Chiu & Minku), mesmos parâmetros padrão."""

    name = "ddm_oci"

    def __init__(self, min_num_instances=30, warning_level=2.0, outcontrol_level=3.0,
                 fading_factor=0.999, theta=0.99, n_classes=2):
        self.min_n = min_num_instances
        self.warning_level = warning_level
        self.outcontrol_level = outcontrol_level
        self.fading = fading_factor
        self.theta = theta
        self.k = n_classes
        self.change = False
        self.initialized = False
        self._reset()

    def _reset(self):
        self.recall_est = [0.0] * self.k
        self.recall_b = [0.0] * self.k
        self.size_est = [1.0 / self.k] * self.k
        self.size_b = [1.0 / self.k] * self.k
        self.n = 0
        self.psmax = 5e-324  # Double.MIN_VALUE
        self.pmax = 5e-324
        self.smax = 5e-324

    def _class_size(self, c):
        return self.size_est[c] / self.size_b[c] if self.size_b[c] > 0 else 0.0

    def _minority(self):
        idx = 0
        for c in range(1, self.k):
            if self._class_size(c) <= self._class_size(idx):
                idx = c
        return idx

    def update(self, error, y):
        if self.change or not self.initialized:
            self._reset()
            self.initialized = True
        for c in range(self.k):
            self.size_est[c] = self.theta * self.size_est[c] + (1.0 if c == y else 0.0)
            self.size_b[c] = self.theta * self.size_b[c] + 1.0
        self.recall_est[y] = self.fading * self.recall_est[y] + (1.0 if error == 0 else 0.0)
        self.recall_b[y] = self.fading * self.recall_b[y] + 1.0

        mi = self._minority()
        b = self.recall_b[mi]
        p = self.recall_est[mi] / b if b > 0 else 0.0
        s = math.sqrt(p * (1 - p) / b) if b > 0 else 0.0
        self.n += 1
        self.change = False
        if self.n <= self.min_n:
            return False
        if p + s >= self.psmax:
            self.pmax, self.smax, self.psmax = p, s, p + s
        if p - s <= self.pmax - self.outcontrol_level * self.smax:
            self.change = True
        return self.change


DETECTORS = ["adwin", "ddm", "hddm_a", "hddm_w", "ddm_oci", "none"]

LABELS = {
    "adwin": "ADWIN (original)",
    "ddm": "DDM",
    "hddm_a": "HDDM$_A$",
    "hddm_w": "HDDM$_W$",
    "ddm_oci": "DDM-OCI",
    "none": "Sem detector",
}


def make_detector(name: str) -> BaseDetector:
    if name == "adwin":
        return ADWINDetector()
    if name == "ddm":
        return RiverBinaryDetector("ddm", drift.binary.DDM())
    if name == "hddm_a":
        return RiverBinaryDetector("hddm_a", drift.binary.HDDM_A())
    if name == "hddm_w":
        return RiverBinaryDetector("hddm_w", drift.binary.HDDM_W())
    if name == "ddm_oci":
        return DDMOCIDetector()
    if name == "none":
        return NoDetector()
    raise ValueError(f"detector desconhecido: {name}")
