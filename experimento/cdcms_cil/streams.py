"""Geradores de data streams artificiais com drift e desbalanceamento.

Reproduz, em NumPy, a configuração descrita no material suplementar de
Chiu & Minku (2025), que usa os geradores do MOA:

* cada conceito tem 20.000 exemplos;
* a transição entre conceitos segue a sigmoide do ``ConceptDriftStream`` do
  MOA, com largura 1 (drift abrupto) ou 2.000 (drift gradual);
* SEA2 = f5 -> f1 -> f4 -> f3 -> f2, STAGGER2 = f2 -> f3 -> f1 -> f2 e
  Agrawal3 = f4 -> f2 -> f1 -> f3 -> f4;
* o desbalanceamento é imposto por amostragem por rejeição: a cada passo
  sorteia-se a classe desejada (classe 1 = minoritária) e geram-se exemplos
  do conceito corrente até obter um exemplo dessa classe;
* os atributos numéricos são normalizados (min-max) no stream inteiro.

Os geradores seguem as definições do MOA (e não as do ``river``, que tem
rótulos invertidos no Agrawal e um erro na função 5). O SEA usa 10% de ruído
e o Agrawal 5% de perturbação, que são os valores padrão do MOA.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CONCEPT_LENGTH = 20_000
DRIFT_WIDTH = {"abrupt": 1, "gradual": 2_000}

# Sequências de conceitos (Tabela II do material suplementar).
SEQUENCES = {
    "sea": [5, 1, 4, 3, 2],        # SEA2
    "stagger": [2, 3, 1, 2],       # STAGGER2
    "agrawal": [4, 2, 1, 3, 4],    # Agrawal3
}

SEA_THRESHOLDS = {1: 8.0, 2: 9.0, 3: 7.0, 4: 9.5, 5: 4.0}
SEA_NOISE = 0.10
AGRAWAL_PERTURBATION = 0.05


# ---------------------------------------------------------------------------
# Definição dos conceitos. Cada função recebe (rng, m) e devolve
# (numéricos [m, d_num], nominais [m, d_nom] com códigos inteiros, rótulos [m]).
# ---------------------------------------------------------------------------

def _sea(concept: int):
    threshold = SEA_THRESHOLDS[concept]

    def gen(rng: np.random.Generator, m: int):
        x = rng.uniform(0.0, 10.0, size=(m, 3))
        y = (x[:, 0] + x[:, 1] > threshold).astype(np.int8)
        flip = rng.random(m) < SEA_NOISE
        y[flip] = 1 - y[flip]
        return x, np.zeros((m, 0), dtype=np.int16), y

    return gen


def _stagger(concept: int):
    # size: 0 small, 1 medium, 2 large | color: 0 red, 1 blue, 2 green
    # shape: 0 circle, 1 square, 2 triangle
    def gen(rng: np.random.Generator, m: int):
        nom = rng.integers(0, 3, size=(m, 3)).astype(np.int16)
        size, color, shape = nom[:, 0], nom[:, 1], nom[:, 2]
        if concept == 1:
            y = (size == 0) & (color == 0)
        elif concept == 2:
            y = (color == 2) | (shape == 0)
        elif concept == 3:
            y = (size == 1) | (size == 2)
        else:  # pragma: no cover
            raise ValueError(concept)
        return np.zeros((m, 0)), nom, y.astype(np.int8)

    return gen


def _between(v, lo, hi):
    return (lo <= v) & (v <= hi)


def _agrawal_group_a(concept, salary, commission, age, elevel, loan, hvalue, hyears):
    """Condição do grupo A (classe 0) das funções de Agrawal et al. (1993)."""
    young, middle = age < 40, (age >= 40) & (age < 60)
    old = age >= 60
    if concept == 1:
        return young | old
    if concept == 2:
        return (young & _between(salary, 50_000, 100_000)) | (
            middle & _between(salary, 75_000, 125_000)) | (
            old & _between(salary, 25_000, 75_000))
    if concept == 3:
        return (young & np.isin(elevel, [0, 1])) | (
            middle & np.isin(elevel, [1, 2, 3])) | (
            old & np.isin(elevel, [2, 3, 4]))
    if concept == 4:
        r_young = np.where(np.isin(elevel, [0, 1]), _between(salary, 25_000, 75_000),
                           _between(salary, 50_000, 100_000))
        r_middle = np.where(np.isin(elevel, [1, 2, 3]), _between(salary, 50_000, 100_000),
                            _between(salary, 75_000, 125_000))
        r_old = np.where(np.isin(elevel, [2, 3, 4]), _between(salary, 50_000, 100_000),
                         _between(salary, 25_000, 75_000))
        return np.where(young, r_young, np.where(middle, r_middle, r_old))
    if concept == 5:
        r_young = np.where(_between(salary, 50_000, 100_000), _between(loan, 100_000, 300_000),
                           _between(loan, 200_000, 400_000))
        r_middle = np.where(_between(salary, 75_000, 125_000), _between(loan, 200_000, 400_000),
                            _between(loan, 300_000, 500_000))
        r_old = np.where(_between(salary, 25_000, 75_000), _between(loan, 300_000, 500_000),
                         _between(loan, 100_000, 300_000))
        return np.where(young, r_young, np.where(middle, r_middle, r_old))
    total = salary + commission
    if concept == 6:
        return (young & _between(total, 50_000, 100_000)) | (
            middle & _between(total, 75_000, 125_000)) | (
            old & _between(total, 25_000, 75_000))
    if concept == 7:
        return 2.0 * total / 3.0 - loan / 5.0 - 20_000 > 0
    if concept == 8:
        return 2.0 * total / 3.0 - 5_000.0 * elevel - 20_000 > 0
    if concept == 9:
        return 2.0 * total / 3.0 - 5_000.0 * elevel - loan / 5.0 - 10_000 > 0
    if concept == 10:
        equity = np.where(hyears >= 20, hvalue * (hyears - 20.0) / 10.0, 0.0)
        return 2.0 * total / 3.0 - 5_000.0 * elevel + equity / 5.0 - 10_000 > 0
    raise ValueError(concept)  # pragma: no cover


def _perturb(rng, v, lo, hi):
    v = v + (hi - lo) * (2.0 * (rng.random(v.shape) - 0.5)) * AGRAWAL_PERTURBATION
    return np.clip(v, lo, hi)


def _agrawal(concept: int):
    def gen(rng: np.random.Generator, m: int):
        salary = rng.uniform(20_000, 150_000, m)
        commission = np.where(salary >= 75_000, 0.0, rng.uniform(10_000, 75_000, m))
        age = rng.integers(20, 81, m).astype(float)
        elevel = rng.integers(0, 5, m)
        car = rng.integers(1, 21, m)
        zipcode = rng.integers(0, 9, m)
        k = 9.0 - zipcode
        hvalue = k * 100_000.0 * (0.5 + rng.random(m))
        hyears = rng.integers(1, 31, m).astype(float)
        loan = rng.uniform(0, 500_000, m)

        y = (~_agrawal_group_a(concept, salary, commission, age, elevel, loan,
                                hvalue, hyears)).astype(np.int8)

        # Perturbação dos atributos numéricos (feita depois do rótulo, como no MOA).
        salary = _perturb(rng, salary, 20_000, 150_000)
        commission = np.where(commission > 0, _perturb(rng, commission, 10_000, 75_000), 0.0)
        age = np.round(_perturb(rng, age, 20, 80))
        hvalue = np.clip(hvalue + k * 100_000.0 * (2.0 * (rng.random(m) - 0.5))
                         * AGRAWAL_PERTURBATION, k * 50_000.0, k * 150_000.0)
        hyears = np.round(_perturb(rng, hyears, 1, 30))
        loan = _perturb(rng, loan, 0, 500_000)

        num = np.column_stack([salary, commission, age, hvalue, hyears, loan])
        nom = np.column_stack([elevel, car - 1, zipcode]).astype(np.int16)
        return num, nom, y

    return gen


GENERATORS = {"sea": _sea, "stagger": _stagger, "agrawal": _agrawal}

FEATURES = {
    "sea": (["a1", "a2", "a3"], [], []),
    "stagger": ([], ["size", "color", "shape"], [3, 3, 3]),
    "agrawal": (["salary", "commission", "age", "hvalue", "hyears", "loan"],
                ["elevel", "car", "zipcode"], [5, 20, 9]),
}


@dataclass
class Stream:
    """Stream gerado por completo em memória."""

    name: str
    drift_type: str
    minority_ratio: float
    seed: int
    num_names: list
    nom_names: list
    nom_card: list
    X_num: np.ndarray
    X_nom: np.ndarray
    y: np.ndarray
    concept_index: np.ndarray
    drift_points: list
    drift_width: int
    xs: list = field(default_factory=list)       # dicionários para o river
    vecs: np.ndarray | None = None               # vetores one-hot + numéricos

    def __len__(self):
        return len(self.y)

    # ----- conversões entre espaço original e espaço binarizado ---------------
    @property
    def desc_dim(self):
        return sum(self.nom_card) + len(self.num_names)

    def vector_to_dict(self, v: np.ndarray) -> dict:
        """Converte um centro de micro-cluster (one-hot) de volta ao espaço original."""
        x = {}
        pos = 0
        for name, card in zip(self.nom_names, self.nom_card):
            x[name] = f"v{int(np.argmax(v[pos:pos + card]))}"
            pos += card
        for j, name in enumerate(self.num_names):
            x[name] = float(v[pos + j])
        return x

    def _build_views(self):
        n = len(self.y)
        onehots = []
        for j, card in enumerate(self.nom_card):
            oh = np.zeros((n, card))
            oh[np.arange(n), self.X_nom[:, j]] = 1.0
            onehots.append(oh)
        parts = onehots + ([self.X_num] if self.num_names else [])
        self.vecs = np.hstack(parts) if parts else np.zeros((n, 0))
        nom_str = self.X_nom.astype(str)
        xs = []
        for i in range(n):
            x = {name: "v" + nom_str[i, j] for j, name in enumerate(self.nom_names)}
            for j, name in enumerate(self.num_names):
                x[name] = float(self.X_num[i, j])
            xs.append(x)
        self.xs = xs


def drift_points(name: str) -> list:
    n_concepts = len(SEQUENCES[name])
    return [CONCEPT_LENGTH * k for k in range(1, n_concepts)]


def make_stream(name: str, drift_type: str, minority_ratio: float, seed: int,
                length: int | None = None) -> Stream:
    """Gera o stream completo.

    ``minority_ratio`` é a proporção da classe 1 (minoritária): 0.5, 0.2 ou 0.1.
    ``length`` permite gerar um prefixo menor (útil em testes).
    """
    seq = SEQUENCES[name]
    total = CONCEPT_LENGTH * len(seq)
    n = total if length is None else min(length, total)
    width = DRIFT_WIDTH[drift_type]
    points = drift_points(name)
    rng = np.random.default_rng(seed)

    # Conceito de cada passo, como no ConceptDriftStream aninhado do MOA:
    # passa-se para o conceito k+1 com probabilidade sigmoide(4 (t - p_k) / w).
    t = np.arange(n, dtype=float)
    passed = np.ones(n, dtype=bool)
    concept_idx = np.zeros(n, dtype=np.int64)
    for p in points:
        prob = 1.0 / (1.0 + np.exp(np.clip(-4.0 * (t - p) / width, -700, 700)))
        go = rng.random(n) < prob
        passed &= go
        concept_idx += passed

    desired = (rng.random(n) < minority_ratio).astype(np.int8)

    num_names, nom_names, nom_card = FEATURES[name]
    X_num = np.zeros((n, len(num_names)))
    X_nom = np.zeros((n, len(nom_names)), dtype=np.int16)
    y = np.zeros(n, dtype=np.int8)

    for ci in np.unique(concept_idx):
        gen = GENERATORS[name](seq[ci])
        for cls in (0, 1):
            idx = np.flatnonzero((concept_idx == ci) & (desired == cls))
            filled = 0
            while filled < len(idx):
                need = len(idx) - filled
                num, nom, lab = gen(rng, max(1024, need * 4))
                ok = np.flatnonzero(lab == cls)[:need]
                if len(ok) == 0:
                    continue
                dst = idx[filled:filled + len(ok)]
                if num_names:
                    X_num[dst] = num[ok]
                if nom_names:
                    X_nom[dst] = nom[ok]
                y[dst] = cls
                filled += len(ok)

    if num_names:  # normalização min-max no stream inteiro
        lo, hi = X_num.min(axis=0), X_num.max(axis=0)
        X_num = (X_num - lo) / np.where(hi > lo, hi - lo, 1.0)

    stream = Stream(name=name, drift_type=drift_type, minority_ratio=minority_ratio,
                    seed=seed, num_names=list(num_names), nom_names=list(nom_names),
                    nom_card=list(nom_card), X_num=X_num, X_nom=X_nom, y=y,
                    concept_index=concept_idx, drift_points=[p for p in points if p < n],
                    drift_width=width)
    stream._build_views()
    return stream
