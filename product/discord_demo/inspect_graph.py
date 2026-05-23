"""
Read-only Driftgraph inspector. Prints what the bot has been told,
what it currently believes, and the supersession chains.

Run while the bot is live; this only reads, doesn't mutate. Useful
for debugging "why didn't the bot fire?" or "what does it think
the current state is?"

Multi-project: every invocation must specify ``--project <name>``.
The project is looked up in ``projects.yaml`` and the inspector opens
its session against that project's Neo4j database. There is no
implicit default — passing the wrong project would silently print
empty results instead of failing loudly, and projects can have
identical-looking schemas, so we require the explicit choice.

    sdr-benchmark/Scripts/python.exe product/discord_demo/inspect_graph.py --project sparkeye
    sdr-benchmark/Scripts/python.exe product/discord_demo/inspect_graph.py --project sparkeye --since-min 60 --source discord_chat
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Same noise suppression as the bot — the inspector hits not-yet-existing
# relationship types on every empty-graph run.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)
logging.getLogger("neo4j").setLevel(logging.WARNING)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sdr-benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.v03.schema import connect, DEFAULT_AUTH, DEFAULT_URI  # noqa
from projects import ProjectRegistry, DEFAULT_PROJECTS_YAML            # noqa


def fmt_meta(raw):
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True,
                    help="Project name from projects.yaml (e.g. 'sparkeye'). "
                         "Selects which Neo4j database to inspect.")
    ap.add_argument("--projects-yaml", default=str(DEFAULT_PROJECTS_YAML),
                    help="Override path to projects.yaml.")
    ap.add_argument("--since-min", type=int, default=0,
                    help="Only show episodes/claims observed in the "
                         "last N minutes. 0 = all-time.")
    ap.add_argument("--source", default="",
                    help="Filter Episodes by source (e.g. discord_chat).")
    ap.add_argument("--top-n", type=int, default=20)
    args = ap.parse_args()

    registry = ProjectRegistry.from_yaml(args.projects_yaml)
    try:
        cfg = registry.by_name(args.project)
    except KeyError:
        sys.exit(f"--project {args.project!r} not in {args.projects_yaml}. "
                 f"Known projects: "
                 f"{[p.name for p in registry.all()]}")

    uri = os.environ.get("NEO4J_URI", DEFAULT_URI)
    user = os.environ.get("NEO4J_USER", DEFAULT_AUTH[0])
    pw = os.environ.get("NEO4J_PASSWORD", DEFAULT_AUTH[1])
    drv = connect(uri=uri, auth=(user, pw))

    cutoff_ms = (int(time.time() * 1000) - args.since_min * 60_000
                 if args.since_min > 0 else 0)
    src_filter = (' AND e.source = $src' if args.source else '')
    src_param = {'cutoff': cutoff_ms, 'src': args.source}

    with drv.session(database=cfg.neo4j_database) as s:
        print(f"=== project: {cfg.name} (db={cfg.neo4j_database}) ===")
        print()
        print("=== summary ===")
        c = s.run(
            "MATCH (e:Episode) WHERE e.observed_at >= $cutoff" + src_filter
            + " RETURN count(e) AS n", **src_param).single()["n"]
        print(f"  episodes (filtered):       {c}")
        c = s.run("MATCH (c:Claim) WHERE c.invalidated_at IS NULL "
                  "RETURN count(c) AS n").single()["n"]
        print(f"  live claims (all-time):    {c}")
        c = s.run("MATCH (c:Claim) WHERE c.invalidated_at IS NOT NULL "
                  "RETURN count(c) AS n").single()["n"]
        print(f"  invalidated claims:        {c}")
        c = s.run("MATCH ()-[r:SUPERSEDES]->() RETURN count(r) AS n"
                  ).single()["n"]
        print(f"  SUPERSEDES edges:          {c}")
        print()

        print(f"=== recent episodes (top {args.top_n}, newest first) ===")
        rows = s.run(
            "MATCH (e:Episode) WHERE e.observed_at >= $cutoff" + src_filter
            + " RETURN e.episode_id AS id, e.text AS text, e.source AS src,"
              " e.observed_at AS ts, e.metadata AS meta"
            " ORDER BY e.observed_at DESC LIMIT $n",
            **src_param, n=args.top_n).data()
        for r in rows:
            ts = r.get("ts") or 0
            ts_iso = (time.strftime("%H:%M:%S",
                                     time.localtime(ts / 1000)) if ts else "?")
            meta = fmt_meta(r.get("meta"))
            speaker = meta.get("speaker_display") or meta.get("speaker") or ""
            speaker_str = f" [{speaker}]" if speaker else ""
            print(f"  {ts_iso} {r.get('src','?'):<14}{speaker_str}")
            text = r.get("text") or ""
            print(f"    {text[:120]}")
        print()

        print("=== live claims grouped by topic ===")
        rows = s.run(
            "MATCH (e:Entity)<-[:ABOUT {role:'subject'}]-(c:Claim) "
            "WHERE c.invalidated_at IS NULL "
            "OPTIONAL MATCH (c)-[:HAS_PREDICATE]->(p:Predicate) "
            "RETURN e.canonical AS topic, p.canonical AS pred,"
            "       collect(DISTINCT c.object_text)[..3] AS values,"
            "       count(c) AS n_claims "
            "ORDER BY n_claims DESC LIMIT $n", n=args.top_n).data()
        for r in rows:
            vals = ", ".join(v for v in (r.get("values") or []) if v)
            print(f"  [{r.get('n_claims')}]  {r.get('topic')!r}"
                  f"  | {r.get('pred')!r}  →  {vals}")
        print()

        print(f"=== recent SUPERSEDES (top {args.top_n}, newest first) ===")
        rows = s.run(
            "MATCH (new:Claim)-[r:SUPERSEDES]->(old:Claim) "
            "MATCH (newep:Episode)-[:OBSERVED]->(new) "
            "MATCH (oldep:Episode)-[:OBSERVED]->(old) "
            "OPTIONAL MATCH (old)-[:ABOUT {role:'subject'}]->(esub:Entity) "
            "RETURN esub.canonical AS topic,"
            "       old.object_text AS old_obj,"
            "       new.object_text AS new_obj,"
            "       newep.observed_at AS ts,"
            "       newep.source AS new_src, oldep.source AS old_src "
            "ORDER BY ts DESC LIMIT $n", n=args.top_n).data()
        for r in rows:
            ts = r.get("ts") or 0
            ts_iso = (time.strftime("%H:%M:%S",
                                     time.localtime(ts / 1000)) if ts else "?")
            print(f"  {ts_iso}  topic={r.get('topic')!r}")
            print(f"    {r.get('old_obj')!r:<40}  →  {r.get('new_obj')!r}")
        if not rows:
            print("  (no SUPERSEDES edges yet)")
    drv.close()


if __name__ == "__main__":
    main()
