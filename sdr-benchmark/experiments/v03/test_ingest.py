"""Smoke test the ingest.py AGE port.

Uses fake Embedder + ClaimExtractor + ConflictJudge so the test
doesn't require Ollama. Validates:
  - Episode + Claim creation
  - Entity / Predicate canonicalization (online ER + reuse)
  - Embeddings land in the right side tables (vector_id reachable)
  - SUPERSEDES + :CHAIN_LINK shadow edges fire together
"""

import os
import random
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Import as a script, not a package — bypass the relative `.embed`
# import in ingest.py by stubbing the local modules.
import types
sys.path.insert(0, str(Path(__file__).parent))

_v03 = types.ModuleType("v03_pkg")
sys.modules["v03_pkg"] = _v03

# Use the live embed.py / extract.py modules but expose them under our
# stub package so the `from .embed import Embedder` in ingest works.
import importlib.util
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

HERE = Path(__file__).parent
_load("v03_pkg.embed", HERE / "embed.py")
_load("v03_pkg.extract", HERE / "extract.py")

# Now load the ported ingest under the v03_pkg name so its relative
# imports resolve.
spec = importlib.util.spec_from_file_location(
    "v03_pkg.ingest", HERE / "ingest.py"
)
ingest_mod = importlib.util.module_from_spec(spec)
sys.modules["v03_pkg.ingest"] = ingest_mod
spec.loader.exec_module(ingest_mod)

from schema import init_schema, drop_all, connect, EMB_DIM


def passing(name):
    print(f"  ✓ {name}")


# ────────────────────────────────────────────────────────────────────
#  Fakes — no Ollama required
# ────────────────────────────────────────────────────────────────────


class FakeEmbedder:
    """Deterministic embedder keyed by text hash. Different strings ->
    different vectors; same string -> identical vector."""

    def __init__(self, dim=EMB_DIM):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        if not text:
            return [0.0] * self.dim
        rng = random.Random(hash(text) & 0xFFFFFFFF)
        v = [rng.uniform(-1, 1) for _ in range(self.dim)]
        # Normalize so cosine works as expected
        norm = (sum(x * x for x in v)) ** 0.5
        return [x / norm for x in v]


class FakeExtractor:
    """Yields the claims you tell it to via constructor."""

    def __init__(self, claims_by_text):
        self._claims_by_text = claims_by_text

    def extract(self, text):
        return self._claims_by_text.get(text, [])


class AlwaysSupersedeJudge:
    """Marks every prior claim as superseded. For testing the
    SUPERSEDES + :CHAIN_LINK write path."""

    def judge(self, **kw):
        return {
            "supersedes": True,
            "contradiction_p": 0.95,
            "rationale": f"test verdict between {kw.get('premise_subject')!r} "
                         f"and {kw.get('hypothesis_subject')!r}",
        }


def main():
    PROJECT = "ingest_port_test"
    drv = connect()
    drop_all(drv, PROJECT)
    init_schema(drv, PROJECT)
    passing(f"clean substrate at project '{PROJECT}'")

    embedder = FakeEmbedder()
    extractor = FakeExtractor({
        "alice has 3 dogs": [
            {"subject": "alice", "predicate": "has", "object": "3 dogs",
             "polarity": "positive", "confidence": 0.9},
        ],
        "alice has 5 dogs": [
            {"subject": "alice", "predicate": "has", "object": "5 dogs",
             "polarity": "positive", "confidence": 0.9},
        ],
    })

    Ingestor = ingest_mod.Ingestor
    ing = Ingestor(
        driver=drv,
        embedder=embedder,
        extractor=extractor,
        conflict_judge=AlwaysSupersedeJudge(),
        database=PROJECT,
    )

    # First ingest — Alice has 3 dogs.
    r1 = ing.ingest_episode(text="alice has 3 dogs", source="test")
    assert r1.n_claims == 1, r1
    assert r1.n_supersedes == 0
    passing(f"first ingest: {r1.n_claims} claim, 0 supersedes")

    # Verify entity + predicate are in their side tables
    with drv.session(graph=PROJECT) as s:
        with s._conn.cursor() as cur:
            cur.execute(f'SELECT count(*) FROM "{PROJECT}".entity_canon_emb')
            n_ent = cur.fetchone()[0]
            cur.execute(f'SELECT count(*) FROM "{PROJECT}".predicate_canon_emb')
            n_pred = cur.fetchone()[0]
            cur.execute(f'SELECT count(*) FROM "{PROJECT}".episode_text_emb')
            n_ep = cur.fetchone()[0]
            cur.execute(f'SELECT count(*) FROM "{PROJECT}".claim_subject_emb')
            n_clm = cur.fetchone()[0]
    assert n_ent == 2, f"got {n_ent} (expected 2: alice + 3 dogs)"
    assert n_pred == 1, f"got {n_pred} (expected 1: has)"
    assert n_ep == 1, f"got {n_ep} (expected 1 episode)"
    assert n_clm == 1, f"got {n_clm} (expected 1 claim)"
    passing("embeddings landed: 2 entities, 1 predicate, 1 episode, 1 claim")

    # Second ingest — Alice has 5 dogs. Should reuse 'alice' + 'has'
    # entity/predicate, supersede the first claim, write CHAIN_LINK.
    r2 = ing.ingest_episode(text="alice has 5 dogs", source="test")
    assert r2.n_claims == 1
    assert r2.n_supersedes == 1, (
        f"expected 1 supersession, got {r2.n_supersedes}; "
        f"superseded={r2.superseded}"
    )
    passing(f"second ingest: 1 claim, 1 supersession")

    # Verify the SUPERSEDES + CHAIN_LINK edges
    with drv.session(graph=PROJECT) as s:
        rows = s.run(
            """
            MATCH (newc:Claim)-[:SUPERSEDES]->(oldc:Claim)
            RETURN count(*) AS n_sup
            """
        ).single()
        assert rows["n_sup"] == 1, rows
        rows = s.run(
            """
            MATCH (newc:Claim)-[:CHAIN_LINK]->(oldc:Claim)
            RETURN count(*) AS n_chain
            """
        ).single()
        assert rows["n_chain"] == 1, rows
        # rationale_emb in side table
        with s._conn.cursor() as cur:
            cur.execute(
                f'SELECT count(*) FROM "{PROJECT}".supersedes_rationale_emb'
            )
            n_rat = cur.fetchone()[0]
    assert n_rat == 1, n_rat
    passing("SUPERSEDES + CHAIN_LINK shadow + supersedes_rationale_emb all wrote")

    # Entity reuse stats
    assert ing.stats["entities_reused"] >= 1, ing.stats
    assert ing.stats["predicates_reused"] >= 1, ing.stats
    passing(
        f"online ER reused entities ({ing.stats['entities_reused']}) "
        f"+ predicates ({ing.stats['predicates_reused']})"
    )

    # Cleanup
    drop_all(drv, PROJECT)
    print("\nall ingest port tests passed")


if __name__ == "__main__":
    main()
