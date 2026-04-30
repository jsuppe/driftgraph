#!/usr/bin/env python3
"""Smoke test: Neo4j bolt connection + GDS plugin availability +
vector index support."""
from __future__ import annotations

import sys
from neo4j import GraphDatabase

URI = "bolt://localhost:7687"
AUTH = ("neo4j", "v1daypw_local")


def main():
    drv = GraphDatabase.driver(URI, auth=AUTH)
    drv.verify_connectivity()
    print("[ok] bolt connectivity")
    with drv.session() as s:
        v = s.run("CALL dbms.components() YIELD name, versions, edition "
                  "RETURN name, versions, edition").single()
        print(f"[ok] {v['name']} {v['versions'][0]} {v['edition']}")

        try:
            row = s.run("RETURN gds.version() AS v").single()
            print(f"[ok] GDS plugin: {row['v']}")
        except Exception as e:
            print(f"[FAIL] GDS plugin not loaded: {e}")
            sys.exit(2)

        # 2-line vector-index support check (5.x)
        try:
            s.run("CREATE VECTOR INDEX smoke_vec IF NOT EXISTS "
                  "FOR (n:_Smoke) ON n.emb "
                  "OPTIONS { indexConfig: { "
                  "`vector.dimensions`: 4, "
                  "`vector.similarity_function`: 'cosine' } }")
            print("[ok] vector index DDL accepted")
            s.run("DROP INDEX smoke_vec IF EXISTS")
        except Exception as e:
            print(f"[FAIL] vector index unsupported: {e}")
            sys.exit(3)

        # GDS PPR availability check (procedure metadata)
        try:
            row = s.run(
                "CALL gds.list() YIELD name "
                "WHERE name = 'gds.pageRank.stream' "
                "RETURN count(*) AS c"
            ).single()
            assert row["c"] >= 1, "gds.pageRank.stream not registered"
            print("[ok] gds.pageRank.stream registered")
        except Exception as e:
            print(f"[FAIL] PPR procedure check: {e}")
            sys.exit(4)

    drv.close()
    print("[ALL OK]")


if __name__ == "__main__":
    main()
