"""Smoke test schema.py port against <linux-host>."""
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent))
from schema import (
    SIDE_TABLES, connect, init_schema, drop_all, reset_schema,
    graph_exists, EMB_DIM,
)


def passing(name):
    print(f"  ✓ {name}")


def main():
    PROJECT = "schema_port_test"
    drv = connect()
    passing(f"connect() with DRIFTGRAPH_DB_URL")

    # Start clean
    drop_all(drv, PROJECT)
    assert not graph_exists(drv, PROJECT)
    passing("drop_all idempotent (no-op when absent)")

    # Create
    init_schema(drv, PROJECT)
    assert graph_exists(drv, PROJECT)
    passing("init_schema creates AGE graph")

    # Confirm all side tables exist + have HNSW indexes
    with drv.session(graph=PROJECT) as s:
        with s._conn.cursor() as cur:
            for entry in SIDE_TABLES:
                cur.execute(
                    "SELECT count(*) FROM information_schema.tables "
                    "WHERE table_schema = %s AND table_name = %s",
                    (PROJECT, entry["name"]),
                )
                (count,) = cur.fetchone()
                assert count == 1, f"missing side table {entry['name']}"
                # HNSW index?
                cur.execute(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE schemaname = %s AND tablename = %s "
                    "AND indexname = %s",
                    (PROJECT, entry["name"], entry["name"] + "_hnsw"),
                )
                row = cur.fetchone()
                assert row is not None, f"missing HNSW index on {entry['name']}"
                assert "hnsw" in row[0].lower()
                assert f"vector({entry['dims']})" in (
                    _get_column_def(cur, PROJECT, entry["name"], "emb")
                )
    passing(f"{len(SIDE_TABLES)} side tables + HNSW indexes present, vector({EMB_DIM})")

    # Confirm idempotency: init_schema again is a no-op
    init_schema(drv, PROJECT)
    passing("init_schema idempotent")

    # reset_schema (drop + create) works
    # Insert something, reset, confirm gone
    with drv.session(graph=PROJECT) as s:
        s.run("CREATE (:Sentinel {id: $i})", i=1)
        rows = s.run("MATCH (n:Sentinel) RETURN n.id AS id").data()
        assert rows[0]["id"] == 1
    reset_schema(drv, PROJECT)
    with drv.session(graph=PROJECT) as s:
        rows = s.run("MATCH (n:Sentinel) RETURN n.id AS id").data()
        assert rows == []
    passing("reset_schema wipes data + re-creates")

    # Cleanup
    drop_all(drv, PROJECT)
    assert not graph_exists(drv, PROJECT)
    passing("drop_all cleanup")

    print("\nall schema port tests passed")


def _get_column_def(cur, schema, table, col):
    cur.execute(
        "SELECT format_type(a.atttypid, a.atttypmod) "
        "FROM pg_attribute a "
        "JOIN pg_class c ON a.attrelid = c.oid "
        "JOIN pg_namespace n ON c.relnamespace = n.oid "
        "WHERE n.nspname = %s AND c.relname = %s AND a.attname = %s",
        (schema, table, col),
    )
    return cur.fetchone()[0]


if __name__ == "__main__":
    main()
