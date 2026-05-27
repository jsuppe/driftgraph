"""
Bot pipeline smoke test — exercises everything except Discord I/O.

Simulates two consecutive Discord messages by manufacturing
``ingest_episode`` calls with the same metadata shape the live bot
produces, then runs the same Cypher fetch the bot uses to surface
alerts. Lets us verify the integration is wired correctly without
needing the bot logged into Discord.

Run:
    sdr-benchmark/Scripts/python.exe product/discord_demo/smoke_test.py

Expects: Neo4j running with v0.3 schema, Ollama with llama3.1:8b
and mxbai-embed-large pulled.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdr-benchmark"))
sys.path.insert(0, str(Path(__file__).parent))

from experiments.v03.schema import connect, init_schema, drop_all  # noqa
from driftgraph_bot import build_ingestor, DriftgraphBot           # noqa


SMOKE_PROJECT = "smoke_test"


def main():
    drv = connect()
    print("[smoke] dropping data + reinitializing schema "
          f"(project={SMOKE_PROJECT})...")
    drop_all(drv, SMOKE_PROJECT)
    init_schema(drv, SMOKE_PROJECT)
    ingestor = build_ingestor(drv, database=SMOKE_PROJECT)

    # Three simulated Discord messages spanning the same topic across
    # speakers + time. The third should fire an alert with a 1-deep
    # "earlier readings" lineage entry pointing at the first.
    fixtures = [
        {
            "msg_id": "1000000000000000001",
            "author": "alice",
            "display": "Alice Chen",
            "text": "Our deployment tool is currently Helm.",
            "ts": int(time.time() * 1000) - 10_000,
        },
        {
            "msg_id": "1000000000000000002",
            "author": "bob",
            "display": "Bob Mitchell",
            "text": "We deploy with ArgoCD now.",
            "ts": int(time.time() * 1000) - 5_000,
        },
        {
            "msg_id": "1000000000000000003",
            "author": "carol",
            "display": "Carol Park",
            "text": "Quick check: deployment tool is Helm, right?",
            "ts": int(time.time() * 1000),
        },
    ]

    for fx in fixtures:
        speaker = f"{fx['author']}@discord"
        episode_text = fx["text"]  # speaker stays in metadata; see bot
        episode_id = f"discord_{fx['msg_id']}"
        print(f"\n[smoke] ingesting: [{fx['display']}] {episode_text}")
        ingestor.ingest_episode(
            text=episode_text,
            source="discord_chat",
            metadata={
                "guild_id": "999",
                "guild_name": "smoke-test-guild",
                "channel_id": "888",
                "channel_name": "general",
                "message_id": fx["msg_id"],
                "speaker": speaker,
                "speaker_display": fx["display"],
                "jump_url": (
                    "https://discord.com/channels/999/888/" + fx["msg_id"]
                ),
            },
            observed_at=fx["ts"],
            episode_id=episode_id,
            source_id=fx["msg_id"],
        )

        # Run the bot's alert query against this episode.
        with drv.session(graph=SMOKE_PROJECT) as s:
            rows = s.run(
                """
                MATCH (ep:Episode {episode_id:$eid})-[:OBSERVED]->(new:Claim)
                       -[r:SUPERSEDES]->(old:Claim)
                MATCH (oldep:Episode)-[:OBSERVED]->(old)
                WHERE oldep.episode_id <> $eid
                OPTIONAL MATCH (old)-[:ABOUT {role:"subject"}]->(esub:Entity)
                OPTIONAL MATCH (old)-[:HAS_PREDICATE]->(p:Predicate)
                OPTIONAL MATCH (old)-[:SUPERSEDES*1..5]->(older:Claim)
                OPTIONAL MATCH (olderep:Episode)-[:OBSERVED]->(older)
                WITH new, old, oldep, esub, p, r,
                     collect(DISTINCT {
                       value: older.object_text,
                       observed_at: olderep.observed_at,
                       metadata: olderep.metadata
                     }) AS earlier_raw
                RETURN
                  esub.canonical AS topic,
                  p.canonical AS predicate,
                  old.subject_text AS old_subject,
                  old.object_text AS old_object,
                  new.object_text AS new_object,
                  oldep.text AS old_text,
                  oldep.metadata AS old_metadata,
                  earlier_raw AS earlier_readings,
                  r.contradiction_p AS confidence,
                  r.rationale AS rationale
                """,
                eid=episode_id,
            ).data()

        print(f"  alerts fired: {len(rows)}")
        for r in rows:
            old_meta = {}
            if isinstance(r.get("old_metadata"), str):
                try:
                    old_meta = json.loads(r["old_metadata"])
                except Exception:
                    pass
            print(f"    topic:    {r.get('topic')!r}")
            print(f"    pred:     {r.get('predicate')!r}")
            print(f"    new:      {r.get('new_object')!r}")
            print(f"    prior:    {r.get('old_object')!r}")
            print(f"    by:       {old_meta.get('speaker_display')}")
            print(f"    jump:     {old_meta.get('jump_url')}")
            print(f"    conf:     {r.get('confidence'):.2f}")
            earlier = [er for er in (r.get("earlier_readings") or [])
                       if er.get("value")]
            print(f"    earlier:  {len(earlier)} prior reading(s)")
            for er in earlier:
                meta = er.get("metadata")
                if isinstance(meta, str):
                    try:
                        meta = json.loads(meta)
                    except Exception:
                        meta = {}
                print(f"              - {er['value']!r} by {(meta or {}).get('speaker_display','?')}")
            print(f"    rationale:{(r.get('rationale') or '')[:120]}")

    # Final state report.
    with drv.session(graph=SMOKE_PROJECT) as s:
        n_eps = s.run("MATCH (e:Episode) RETURN count(e) AS n").single()["n"]
        n_supersedes = s.run(
            "MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS n"
        ).single()["n"]
    print(f"\n[smoke] final: {n_eps} episodes, {n_supersedes} SUPERSEDES")
    print("[smoke] OK" if n_supersedes >= 1 else "[smoke] WARNING: no SUPERSEDES fired")
    drv.close()


if __name__ == "__main__":
    main()
