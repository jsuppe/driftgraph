"""Smoke test retrieve.py AGE port against <linux-host>.

End-to-end: ingest a few episodes, then ask the retriever to find
matching claims. Uses FakeEmbedder + recognition stub (skips Ollama).
"""

import os
import random
import sys
import importlib.util
import types
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

# Set up the relative-import shim so ingest/retrieve work without
# installation.
_v03 = types.ModuleType("v03_pkg")
sys.modules["v03_pkg"] = _v03
def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sys.modules[n] = m
    sp.loader.exec_module(m)
    return m

_load("v03_pkg.embed", HERE / "embed.py")
_load("v03_pkg.extract", HERE / "extract.py")
ingest_mod = _load("v03_pkg.ingest", HERE / "ingest.py")
retrieve_mod = _load("v03_pkg.retrieve", HERE / "retrieve.py")

from schema import init_schema, drop_all, connect, EMB_DIM


def passing(name):
    print(f"  ✓ {name}")


class FakeEmbedder:
    def __init__(self, dim=EMB_DIM):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        if not text:
            return [0.0] * self.dim
        rng = random.Random(hash(text) & 0xFFFFFFFF)
        v = [rng.uniform(-1, 1) for _ in range(self.dim)]
        norm = (sum(x * x for x in v)) ** 0.5
        return [x / norm for x in v]


class FakeExtractor:
    """Returns a single claim per text, where subject is the first word."""

    def extract(self, text):
        words = text.split()
        if len(words) < 3:
            return []
        return [{
            "subject": words[0],
            "predicate": words[1],
            "object": " ".join(words[2:]),
            "polarity": "positive",
            "confidence": 0.9,
        }]


def main():
    PROJECT = "retrieve_port_test"
    drv = connect()
    drop_all(drv, PROJECT)
    init_schema(drv, PROJECT)
    passing(f"clean substrate at '{PROJECT}'")

    embedder = FakeEmbedder()
    extractor = FakeExtractor()
    Ingestor = ingest_mod.Ingestor
    ing = Ingestor(
        driver=drv,
        embedder=embedder,
        extractor=extractor,
        database=PROJECT,
    )

    facts = [
        "alice runs marathons every weekend",
        "bob writes books about gardening",
        "carol plays piano in jazz clubs",
        "dave teaches physics at the university",
        "eve climbs mountains in colorado",
    ]
    for f in facts:
        ing.ingest_episode(text=f, source="test")
    passing(f"ingested {len(facts)} episodes / claims")

    # Build retriever — bypass Ollama by stubbing _recognition
    HippoRetriever = retrieve_mod.HippoRetriever
    retriever = HippoRetriever(
        driver=drv,
        embedder=embedder,
        recall_k=10,
        seed_top_n=3,
        final_k=5,
        database=PROJECT,
    )
    # Skip the LLM call entirely for the smoke test.
    retriever._recognition = lambda q, cs: [0.7] * len(cs)

    # Query for the exact subject of one claim — recall should return it.
    results = retriever.query("alice")
    assert results, "no results from recall"
    cids_top3 = [r.claim_id for r in results[:3]]
    passing(f"query returned {len(results)} results (top claim_id: {results[0].claim_id})")

    # PPR sanity: ppr_score should be > 0 for at least one result
    # (assuming the seed entity has connected claims).
    n_with_ppr = sum(1 for r in results if r.ppr_score > 0)
    assert n_with_ppr >= 1, f"PPR didn't score anything: {[r.ppr_score for r in results]}"
    passing(f"client-side PPR ran, scored {n_with_ppr}/{len(results)} results > 0")

    # Recall scores are cosine similarity in [-1, 1] (pgvector
    # surfaces small negatives when normalized random embeddings
    # happen to land slightly antiparallel).
    for r in results:
        assert -1.0 <= r.recall_score <= 1.0, r.recall_score
    passing("recall scores in [-1, 1] (cosine via pgvector)")

    # Final score is a convex combo of three signals each in [-1, 1];
    # final stays within that range.
    for r in results:
        assert -1.0 <= r.final_score <= 1.0, r.final_score
    passing("final scores within expected bounds")

    # Cleanup
    drop_all(drv, PROJECT)
    print("\nall retrieve port tests passed")


if __name__ == "__main__":
    main()
