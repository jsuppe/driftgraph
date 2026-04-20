"""
Baselines for continual learning comparison.
All operate on the same SDR encodings for fair comparison.
"""

import numpy as np
from collections import defaultdict


class KNNBaseline:
    """Store-all KNN. Upper bound for memory, lower bound for compression."""

    def __init__(self, k: int = 7):
        self.k = k
        self.store: list[tuple[np.ndarray, int]] = []

    def learn(self, sdr: np.ndarray, label: int):
        self.store.append((sdr.copy(), label))

    def classify(self, query: np.ndarray) -> int | None:
        if not self.store:
            return None
        scores = []
        active = np.sum(query)
        if active == 0:
            return None
        for sdr, lbl in self.store:
            sc = int(np.sum(query & sdr)) / active
            scores.append((sc, lbl))
        scores.sort(reverse=True)
        votes = defaultdict(float)
        for sc, lbl in scores[:self.k]:
            votes[lbl] += sc
        return max(votes, key=votes.get) if votes else None

    def classify_batch(self, queries: np.ndarray) -> list:
        return [self.classify(q) for q in queries]

    @property
    def size(self):
        return len(self.store)


class EWCPrototypeBaseline:
    """
    Fixed-capacity prototype memory with EWC-style importance weighting.
    Isolates the value of weight protection from graph structure.
    """

    def __init__(self, sdr_dim: int = 2048, per_class: int = 20, lr: float = 0.01,
                 seed: int = 42):
        self.sdr_dim = sdr_dim
        self.max_per_class = per_class
        self.lr = lr
        self.protos: dict[int, list] = {}
        self.rng = np.random.default_rng(seed)

    def learn(self, sdr: np.ndarray, label: int):
        if label not in self.protos:
            self.protos[label] = []
        ps = self.protos[label]
        best_i, best_s = -1, -1.0
        active = np.sum(sdr)
        if active == 0:
            return
        for i, (p, _) in enumerate(ps):
            s = int(np.sum(sdr & p)) / active
            if s > best_s:
                best_s, best_i = s, i

        if best_s > 0.4 and best_i >= 0:
            p, imp = ps[best_i]
            prot = 1.0 - 0.9 * imp
            diff = sdr.astype(np.float32) - p.astype(np.float32)
            fp = np.abs(diff) * self.lr * prot
            flips = self.rng.random(self.sdr_dim) < fp
            u = p.copy()
            u[flips & (diff > 0)] = 1
            u[flips & (diff < 0)] = 0
            ps[best_i] = (u, np.minimum(1.0, imp + 0.01))
        elif len(ps) < self.max_per_class:
            ps.append((sdr.copy(), np.zeros(self.sdr_dim, dtype=np.float32)))

    def classify(self, query: np.ndarray, k: int = 5) -> int | None:
        active = np.sum(query)
        if active == 0:
            return None
        scores = []
        for label, ps in self.protos.items():
            for p, _ in ps:
                s = int(np.sum(query & p)) / active
                scores.append((s, label))
        scores.sort(reverse=True)
        votes = defaultdict(float)
        for s, l in scores[:k]:
            votes[l] += s
        return max(votes, key=votes.get) if votes else None

    def classify_batch(self, queries: np.ndarray) -> list:
        return [self.classify(q) for q in queries]

    @property
    def size(self):
        return sum(len(p) for p in self.protos.values())


class NaiveBaseline:
    """
    Fixed-capacity prototypes with NO importance protection.
    Shows how bad catastrophic forgetting gets without protection.
    """

    def __init__(self, sdr_dim: int = 2048, per_class: int = 20, lr: float = 0.05,
                 seed: int = 42):
        self.sdr_dim = sdr_dim
        self.max_per_class = per_class
        self.lr = lr
        self.protos: dict[int, list] = {}
        self.rng = np.random.default_rng(seed)

    def learn(self, sdr: np.ndarray, label: int):
        if label not in self.protos:
            self.protos[label] = []
        ps = self.protos[label]
        best_i, best_s = -1, -1.0
        active = np.sum(sdr)
        if active == 0:
            return
        for i, p in enumerate(ps):
            s = int(np.sum(sdr & p)) / active
            if s > best_s:
                best_s, best_i = s, i

        if best_s > 0.4 and best_i >= 0:
            # No protection — aggressive update
            p = ps[best_i]
            diff = sdr.astype(np.float32) - p.astype(np.float32)
            fp = np.abs(diff) * self.lr
            flips = self.rng.random(self.sdr_dim) < fp
            u = p.copy()
            u[flips & (diff > 0)] = 1
            u[flips & (diff < 0)] = 0
            ps[best_i] = u
        elif len(ps) < self.max_per_class:
            ps.append(sdr.copy())

    def classify(self, query: np.ndarray, k: int = 5) -> int | None:
        active = np.sum(query)
        if active == 0:
            return None
        scores = []
        for label, ps in self.protos.items():
            for p in ps:
                s = int(np.sum(query & p)) / active
                scores.append((s, label))
        scores.sort(reverse=True)
        votes = defaultdict(float)
        for s, l in scores[:k]:
            votes[l] += s
        return max(votes, key=votes.get) if votes else None

    def classify_batch(self, queries: np.ndarray) -> list:
        return [self.classify(q) for q in queries]

    @property
    def size(self):
        return sum(len(p) for p in self.protos.values())
