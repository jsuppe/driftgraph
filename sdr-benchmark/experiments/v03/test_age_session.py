"""Smoke test the age_session adapter against the live <linux-host> substrate.

Run as:
    DRIFTGRAPH_DB_URL=postgresql://driftgraph:<pw>@<linux-host>:5433/driftgraph \
        python test_age_session.py
"""

import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))
from age_session import GraphDatabase, Node, Relationship, UnsupportedFeature

DSN = os.environ.get("DRIFTGRAPH_DB_URL")
if not DSN:
    sys.exit("set DRIFTGRAPH_DB_URL env var first")


def passing(name):
    print(f"  ✓ {name}")


def failing(name, err):
    print(f"  ✗ {name}: {err}")


def main():
    drv = GraphDatabase.driver(DSN, default_graph="adapter_test")

    drv.verify_connectivity()
    passing("verify_connectivity")

    # Create a private graph for this test run
    import psycopg as _pg
    with drv.session(graph="ag_catalog") as s:
        with s._conn.cursor() as cur:
            try:
                cur.execute("SELECT * FROM ag_catalog.drop_graph('adapter_test', true)")
            except _pg.errors.InvalidSchemaName:
                s._conn.rollback()  # fresh run
        s._conn.commit()
    drv2 = GraphDatabase.driver(DSN, default_graph="adapter_test")
    with drv2.session(graph="ag_catalog") as s:
        with s._conn.cursor() as cur:
            cur.execute("SELECT * FROM ag_catalog.create_graph('adapter_test')")
        s._conn.commit()
    passing("create_graph (via raw cursor)")

    # Now actually use the adapter for cypher ops
    with drv2.session() as s:
        # Round-trip: create nodes + edges, read them back
        result = s.run("""
            CREATE (a:Greeting {text: $hi})-[r:SAYS {weight: $w}]->(b:World {text: $w2})
            RETURN a AS greeting, b AS world, r AS rel
        """, hi="hello age", w=0.5, w2="planet")
        record = result.single()
        if not record:
            return failing("create + return", "no row")
        g = record["greeting"]
        w = record["world"]
        r = record["rel"]
        assert isinstance(g, Node) and g["text"] == "hello age", f"got {g!r}"
        assert isinstance(w, Node) and w["text"] == "planet", f"got {w!r}"
        assert isinstance(r, Relationship) and r["weight"] == 0.5, f"got {r!r}"
        passing("create + return + parse Node/Relationship")

        # Multi-row MATCH with ORDER BY — must reference the RETURN
        # alias (not i.n) because the adapter moves ORDER BY to outer SQL.
        s.run("CREATE (:Item {n: $n})", n=1)
        s.run("CREATE (:Item {n: $n})", n=2)
        s.run("CREATE (:Item {n: $n})", n=3)
        rows = s.run("MATCH (i:Item) RETURN i.n AS n ORDER BY n").data()
        assert [r["n"] for r in rows] == [1, 2, 3], f"got {rows}"
        passing("multi-row MATCH + ORDER BY <alias>")

        # UNWIND + parameter list
        rows = s.run(
            "UNWIND $xs AS x RETURN x * x AS sq", xs=[1, 2, 3, 4]
        ).data()
        assert [r["sq"] for r in rows] == [1, 4, 9, 16], f"got {rows}"
        passing("UNWIND with list parameter")

        # OPTIONAL MATCH that returns NULL — note we MUST alias every
        # return expression (the adapter infers column names from AS).
        rows = s.run("""
            MATCH (g:Greeting)
            OPTIONAL MATCH (g)-[:NOPE]->(x)
            RETURN g.text AS text, x AS missing
        """).data()
        assert rows and rows[0]["missing"] is None, f"got {rows}"
        passing("OPTIONAL MATCH returning NULL")

        # Variable-length path (single rel type — verified earlier)
        s.run("""
            CREATE (a:Node {id: 1})-[:LINK]->(b:Node {id: 2})-[:LINK]->(c:Node {id: 3})
        """)
        rows = s.run("""
            MATCH path = (a:Node {id: 1})-[:LINK*0..3]->(d:Node)
            RETURN d.id AS endpoint, length(path) AS hops
            ORDER BY hops ASC
        """).data()
        assert [(r["endpoint"], r["hops"]) for r in rows] == [
            (1, 0), (2, 1), (3, 2)
        ], f"got {rows}"
        passing("variable-length path [:LINK*0..3]")

        # Refuse vector / GDS
        try:
            s.run("CALL db.index.vector.queryNodes('foo', 5, $emb)", emb=[0.0])
            return failing("vector guard", "should have raised")
        except UnsupportedFeature:
            passing("vector guard raises UnsupportedFeature")
        try:
            s.run("CALL gds.pageRank.stream('g')")
            return failing("gds guard", "should have raised")
        except UnsupportedFeature:
            passing("gds guard raises UnsupportedFeature")

    # Cleanup
    with drv2.session(graph="ag_catalog") as s:
        with s._conn.cursor() as cur:
            cur.execute("SELECT * FROM ag_catalog.drop_graph('adapter_test', true)")
        s._conn.commit()
    passing("drop_graph cleanup")

    print("\nall adapter smoke tests passed")


if __name__ == "__main__":
    main()
