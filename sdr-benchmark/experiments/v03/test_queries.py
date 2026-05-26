"""Smoke test queries.py AGE port."""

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

from schema import init_schema, drop_all, connect, EMB_DIM
import queries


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
    def __init__(self, claims_by_text):
        self._t = claims_by_text

    def extract(self, text):
        return self._t.get(text, [])


class AlwaysSupersedeJudge:
    def judge(self, **kw):
        return {"supersedes": True, "contradiction_p": 0.95,
                "rationale": "test verdict"}


def main():
    PROJECT = "queries_port_test"
    drv = connect()
    drop_all(drv, PROJECT)
    init_schema(drv, PROJECT)
    passing(f"clean substrate at '{PROJECT}'")

    embedder = FakeEmbedder()
    extractor = FakeExtractor({
        "alice has 3 dogs": [{
            "subject": "alice", "predicate": "has", "object": "3 dogs",
            "polarity": "positive", "confidence": 0.9,
        }],
        "alice has 5 dogs": [{
            "subject": "alice", "predicate": "has", "object": "5 dogs",
            "polarity": "positive", "confidence": 0.9,
        }],
        "alice has 7 dogs": [{
            "subject": "alice", "predicate": "has", "object": "7 dogs",
            "polarity": "positive", "confidence": 0.9,
        }],
    })

    Ingestor = ingest_mod.Ingestor
    ing = Ingestor(
        driver=drv,
        embedder=embedder,
        extractor=extractor,
        conflict_judge=AlwaysSupersedeJudge(),
        database=PROJECT,
    )

    # Ingest three episodes — each supersedes the previous claim.
    r1 = ing.ingest_episode(text="alice has 3 dogs", source="t")
    r2 = ing.ingest_episode(text="alice has 5 dogs", source="t")
    r3 = ing.ingest_episode(text="alice has 7 dogs", source="t")
    head_claim_id = r3.claim_ids[0]
    passing(
        f"ingested 3 episodes with 2 SUPERSEDES "
        f"(head={head_claim_id})"
    )

    # graph_stats
    stats = queries.graph_stats(drv, database=PROJECT)
    assert stats["n_ep"] == 3, stats
    assert stats["n_cl"] == 3, stats
    # 2 entities reused, but each unique S/O creates one — let's just
    # check >= 4 (alice, 3 dogs, 5 dogs, 7 dogs)
    assert stats["n_ent"] >= 4, stats
    assert stats["n_pred"] == 1, stats  # 'has'
    assert stats["n_sup"] == 2, stats
    assert stats["n_invalidated"] == 2, stats
    passing(f"graph_stats: {stats}")

    # active_claims_for_entity — find 'alice' entity_id and query
    with drv.session(graph=PROJECT) as s:
        alice = s.run(
            "MATCH (e:Entity {canonical: 'alice'}) RETURN e.entity_id AS eid"
        ).single()
    assert alice
    actives = queries.active_claims_for_entity(
        drv, alice["eid"], database=PROJECT
    )
    assert len(actives) == 1, actives
    assert actives[0]["object_text"] == "7 dogs", actives[0]
    passing("active_claims_for_entity returns only the head claim")

    # claim_history_for_subject — should return all 3
    hist = queries.claim_history_for_subject(
        drv, entity_id=alice["eid"], include_superseded=True,
        database=PROJECT
    )
    assert len(hist) == 3, hist
    # ordered observed_at ASC
    assert (hist[0]["object_text"], hist[-1]["object_text"]) == ("3 dogs", "7 dogs")
    passing("claim_history_for_subject returns all 3 ordered ASC")

    # supersession_lineage — from head, walk back via SUPERSEDES
    lineage = queries.supersession_lineage(
        drv, head_claim_id, max_hops=10, database=PROJECT
    )
    # Lineage = head (depth 0) -> middle (depth 1) -> oldest (depth 2)
    assert len(lineage) >= 2, f"got {lineage}"
    depths = [r["depth"] for r in lineage]
    assert depths == sorted(depths), f"not sorted by depth: {depths}"
    passing(f"supersession_lineage: {len(lineage)} steps, depths {depths}")

    # episode_supersessions — for the head episode, it's the winner
    ep_sups = queries.episode_supersessions(
        drv, r3.episode_id, database=PROJECT
    )
    assert len(ep_sups["as_winner"]) == 1, ep_sups
    assert len(ep_sups["as_loser"]) == 0, ep_sups
    # For the middle episode, it's both winner and loser.
    mid = queries.episode_supersessions(drv, r2.episode_id, database=PROJECT)
    assert len(mid["as_winner"]) == 1, mid
    assert len(mid["as_loser"]) == 1, mid
    passing(
        f"episode_supersessions: head(W={len(ep_sups['as_winner'])},"
        f"L={len(ep_sups['as_loser'])}) "
        f"mid(W={len(mid['as_winner'])},L={len(mid['as_loser'])})"
    )

    drop_all(drv, PROJECT)
    print("\nall queries port tests passed")


if __name__ == "__main__":
    main()
