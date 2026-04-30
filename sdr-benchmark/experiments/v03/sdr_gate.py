"""
SDR-overlap gate for v0.3 (Phase 0 Hypothesis 3).

Replaces the dense-cosine episode-level conflict gate with a sparse
distributed representation (SDR) overlap signal. The audit listener
reaches 67.9% per-pair on kernel V1 with this signal; the dense
cosine gate plateaued at ~75% per-pair but with high false-positive
rates. SDR overlap is sharper because random pair overlap is ~0.097
(200 active bits / 2048), so a threshold of 0.15 is well above noise.

Stack:
    nomic-embed-text  →  ContrastiveSDREncoder (768 → 2048-bit, 200 active)
                                                ↓
                       SDRInvertedIndex (bit_position → set of episode_ids)
                                                ↓
                  query overlap > τ → topk candidate episodes for the judge

This module is agnostic of Neo4j; it maintains its own in-memory state
keyed by episode_id (string). The Ingestor consults it via a
``find_similar_episodes(emb, k, threshold)`` interface that mirrors the
cosine gate's Cypher query.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Pull in the existing encoder + index from sdr-benchmark.
SDR_BENCH = Path(__file__).resolve().parent.parent.parent
if str(SDR_BENCH) not in sys.path:
    sys.path.insert(0, str(SDR_BENCH))

from encoder import ContrastiveSDREncoder       # noqa: E402
from sdr_index import SDRInvertedIndex          # noqa: E402

from .embed import Embedder, EMB_DIM


class SDRGate:
    """SDR-based episode similarity gate.

    Construct → ``fit(texts)`` on a representative corpus → ``add()``
    each episode as it's ingested → ``find_similar()`` on incoming
    episodes. ``find_similar()`` returns ``(episode_id, overlap)``
    pairs sorted by overlap descending.
    """

    def __init__(self, embedder: Embedder,
                 sdr_dim: int = 2048,
                 num_active: int = 200,
                 whiten_components: int = 256,
                 seed: int = 42):
        self.embedder = embedder
        self.sdr_dim = sdr_dim
        self.num_active = num_active
        self.encoder = ContrastiveSDREncoder(
            input_dim=EMB_DIM,
            sdr_dim=sdr_dim,
            num_active=num_active,
            whiten_components=min(whiten_components, EMB_DIM - 1),
            contrastive_lr=0.0,
            online_whitening=False,
            seed=seed,
        )
        self.index = SDRInvertedIndex(sdr_dim=sdr_dim)
        # Bridge between v0.3 string episode_ids and the SDR index's
        # internal int node ids. Bidirectional.
        self._next_int_id = 1
        self._eid_to_iid: dict[str, int] = {}
        self._iid_to_eid: dict[int, str] = {}
        self._fitted = False

    # ------------------------------------------------------------------

    def fit(self, texts: list[str]) -> None:
        """Fit the SDR encoder on a representative sample of episode
        texts. Idempotent — second call is a no-op."""
        if self._fitted:
            return
        if not texts:
            raise ValueError("SDRGate.fit() requires at least one text")
        # Use the embedder's batch interface (cache is helpful too).
        feats_list = []
        for t in texts:
            feats_list.append(self.embedder.embed(t or ""))
        feats = np.array(feats_list, dtype=np.float32)
        self.encoder.fit(feats)
        self._fitted = True

    def _encode(self, text: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("SDRGate.fit() must be called before use")
        emb = np.array(self.embedder.embed(text or ""), dtype=np.float32)
        return self.encoder.encode(emb)

    # ------------------------------------------------------------------

    def add(self, episode_id: str, text: str) -> None:
        """Encode the episode's text into an SDR and add to the
        inverted index. Idempotent — second add of same episode_id
        is ignored."""
        if episode_id in self._eid_to_iid:
            return
        sdr = self._encode(text)
        iid = self._next_int_id
        self._next_int_id += 1
        self._eid_to_iid[episode_id] = iid
        self._iid_to_eid[iid] = episode_id
        self.index.add(iid, sdr)

    def find_similar(self, text: str, *, k: int = 3,
                     min_overlap: float = 0.15,
                     exclude_episode_id: Optional[str] = None
                     ) -> list[tuple[str, float]]:
        """Return ``(episode_id, overlap_score)`` for prior episodes
        whose SDR overlaps the query text's SDR by at least
        ``min_overlap``, sorted by overlap descending. Up to ``k``
        candidates."""
        sdr = self._encode(text)
        # Pull ample candidates because we'll filter by overlap and
        # exclude the calling episode (if any).
        raw = self.index.query(sdr, k=max(k * 2, 8), min_overlap=1)
        out: list[tuple[str, float]] = []
        excluded_iid = (
            self._eid_to_iid.get(exclude_episode_id)
            if exclude_episode_id else None
        )
        for iid, score in raw:
            if iid == excluded_iid:
                continue
            if score < min_overlap:
                continue
            eid = self._iid_to_eid.get(iid)
            if eid is None:
                continue
            out.append((eid, score))
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------------

    def stats(self) -> dict:
        return {
            "n_episodes": len(self._eid_to_iid),
            "fitted": self._fitted,
            "sdr_dim": self.sdr_dim,
            "num_active": self.num_active,
            **self.index.stats(),
        }
