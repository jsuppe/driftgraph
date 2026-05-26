"""
age_session.py — psycopg-based session adapter that mimics the
``neo4j.Session`` API surface used elsewhere in this codebase.

Goals:
 1. Most call sites switch from
        ``from neo4j import GraphDatabase``
    to
        ``from age_session import GraphDatabase``
    with no other changes.
 2. Cypher queries that don't touch Neo4j-specific APIs (vector
    indexes, GDS) run through ``session.run(cypher, **params)``
    unchanged.
 3. Vector lookups (formerly ``CALL db.index.vector.queryNodes(...)``)
    move to a dedicated ``session.vec_query(...)`` call that hits a
    pgvector side table.
 4. Personalized PageRank lives in a separate helper
    (``session.pagerank(...)``) that extracts a subgraph and runs
    networkx.pagerank — no GDS dependency.

The transformations we apply automatically inside ``run()``:

 - Wrap every Cypher in ``SELECT * FROM cypher('<graph>', $$ ... $$, $1)
   AS (<col_list>)`` where ``$1`` is the JSONB parameter map and
   ``<col_list>`` is derived from the Cypher's RETURN clause aliases.
 - Convert the keyword-argument parameters into JSON.
 - Parse returned ``agtype`` values back into Python primitives /
   ``Node`` / ``Relationship`` objects so the result API matches
   neo4j's.

Things we deliberately do NOT do:

 - Cypher-rewriting for vector indexes. Callers must replace those
   call sites with ``session.vec_query(...)`` explicitly; doing it
   silently obscures the semantic shift.
 - GDS preservation. Calls to ``gds.*`` raise ``UnsupportedFeature``.
 - Multi-DB switching (``USE <db>``). The router sets the connection's
   role via ROLE-per-project + the right schema is reached via
   ``search_path``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

import psycopg
from psycopg.rows import dict_row


log = logging.getLogger("age_session")


# ────────────────────────────────────────────────────────────────────
#  Result types — match neo4j.graph.Node / Relationship surface enough
#  for our existing callers.
# ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Node:
    id: int
    labels: frozenset[str]
    properties: dict

    def __getitem__(self, key: str) -> Any:
        return self.properties[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.properties.get(key, default)


@dataclass(frozen=True)
class Relationship:
    id: int
    type: str
    start_id: int
    end_id: int
    properties: dict

    def __getitem__(self, key: str) -> Any:
        return self.properties[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.properties.get(key, default)


class UnsupportedFeature(NotImplementedError):
    """Raised when a Cypher call uses an API the adapter intentionally
    won't translate (notably GDS, db.index.vector.*)."""


# ────────────────────────────────────────────────────────────────────
#  agtype parser — turns the strings AGE returns into Python values
# ────────────────────────────────────────────────────────────────────

# Examples of what AGE hands back as agtype strings:
#   123                        -> 123 (integer)
#   "hello"                    -> "hello" (string, JSON-quoted)
#   [1,2,3]                    -> [1, 2, 3]
#   {"id":..,"label":..}::vertex  -> Node
#   {"id":..,"label":..,"start_id":..,"end_id":..,"properties":..}::edge -> Relationship
#   3.14::numeric              -> 3.14
_TYPE_SUFFIX = re.compile(r"::([a-z_]+)\s*$")


def _strip_type_suffix(s: str) -> tuple[str, Optional[str]]:
    """Split ``"value::typename"`` into ``("value", "typename")`` or
    ``(value, None)`` if no suffix."""
    m = _TYPE_SUFFIX.search(s)
    if not m:
        return s, None
    return s[: m.start()].rstrip(), m.group(1)


def parse_agtype(value: Any) -> Any:
    """Convert AGE's agtype output into a native Python value.

    ``value`` arrives from psycopg as one of:
      - ``str``: the raw agtype literal, with optional ``::type`` suffix
      - ``None``: SQL NULL
      - already a Python primitive (psycopg sometimes decodes for us)
    """
    if value is None or not isinstance(value, str):
        return value

    body, tname = _strip_type_suffix(value)

    # vertex / edge / path are JSON objects with structure we know
    if tname == "vertex":
        obj = json.loads(body)
        return Node(
            id=int(obj["id"]),
            labels=frozenset([obj["label"]]) if obj.get("label") else frozenset(),
            properties=obj.get("properties", {}),
        )
    if tname == "edge":
        obj = json.loads(body)
        return Relationship(
            id=int(obj["id"]),
            type=obj.get("label", ""),
            start_id=int(obj["start_id"]),
            end_id=int(obj["end_id"]),
            properties=obj.get("properties", {}),
        )
    if tname in ("numeric", "float"):
        return float(body)
    if tname == "integer":
        return int(body)

    # No suffix or unknown suffix: fall back to JSON. AGE wraps strings
    # in JSON quotes so "hello" parses to 'hello'; bare numbers parse
    # to int/float; lists and maps parse to list/dict.
    try:
        return json.loads(body)
    except (ValueError, json.JSONDecodeError):
        return body


# ────────────────────────────────────────────────────────────────────
#  RETURN-column inference — figures out how many AS-aliases the
#  caller named so we can build the ``AS (col agtype, ...)`` clause.
# ────────────────────────────────────────────────────────────────────

# Match the final RETURN ... clause. Stops at the next clause keyword
# or end of string. Handles multi-line cypher with trailing whitespace
# (uses \Z for absolute end-of-string rather than \b$ which fails at a
# trailing newline).
_RETURN_RE = re.compile(
    r"\bRETURN\b(.+?)(?=\b(?:ORDER\s+BY|SKIP|LIMIT|UNION)\b|\Z)",
    re.IGNORECASE | re.DOTALL,
)

# AGE doesn't support ORDER BY / LIMIT / SKIP inside the cypher() block.
# We strip them and reattach as outer-SQL clauses on the wrapper SELECT.
_TAIL_RE = re.compile(
    r"(\bORDER\s+BY\b[^;]+?)?(\bSKIP\b\s+\S+)?(\bLIMIT\b\s+\S+)?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)

# Capture each `<expr> AS <alias>` pair. We split on commas first
# (respecting nesting), then look for the alias on each piece.
_ALIAS_RE = re.compile(r"\bAS\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", re.IGNORECASE)


def _split_top_commas(s: str) -> list[str]:
    """Split on commas not inside (), [], {}."""
    depth = 0
    parts: list[str] = []
    last = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[last:i])
            last = i + 1
    parts.append(s[last:])
    return [p.strip() for p in parts if p.strip()]


def infer_columns(cypher: str) -> list[str]:
    """Extract column aliases from the Cypher's RETURN clause.

    Falls back to ``c0, c1, ...`` when an expression has no alias.
    """
    m = _RETURN_RE.search(cypher)
    if not m:
        return ["c0"]  # bare statement (e.g., MERGE without RETURN)
    body = m.group(1).strip()
    pieces = _split_top_commas(body)
    cols: list[str] = []
    for i, piece in enumerate(pieces):
        alias_m = _ALIAS_RE.search(piece)
        if alias_m:
            cols.append(alias_m.group(1))
        else:
            # No `AS name` — use a positional placeholder. Tests can
            # add an alias when they need a stable name.
            cols.append(f"c{i}")
    return cols


# ────────────────────────────────────────────────────────────────────
#  Session — the workhorse
# ────────────────────────────────────────────────────────────────────

class Result:
    """A neo4j-compatible Result subset. Backed by a list of rows so
    callers can iterate / consume multiple times within one call site."""

    def __init__(self, rows: list[dict], columns: list[str]):
        self._rows = rows
        self._cols = columns

    def __iter__(self) -> Iterator["Record"]:
        for row in self._rows:
            yield Record(row, self._cols)

    def single(self) -> Optional["Record"]:
        if not self._rows:
            return None
        return Record(self._rows[0], self._cols)

    def data(self) -> list[dict]:
        return [Record(r, self._cols).data() for r in self._rows]

    def values(self, *keys) -> list[list]:
        if not keys:
            keys = tuple(self._cols)
        return [[Record(r, self._cols).get(k) for k in keys] for r in self._rows]

    def consume(self) -> None:
        """No-op; provided so callers that do `result.consume()` after
        a write don't blow up."""


class Record:
    def __init__(self, row: dict, columns: list[str]):
        self._row = row
        self._cols = columns

    def __getitem__(self, key) -> Any:
        if isinstance(key, int):
            return self._row.get(self._cols[key])
        return self._row.get(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self._row.get(key, default)

    def data(self) -> dict:
        return dict(self._row)

    def keys(self):
        return list(self._cols)

    def values(self):
        return [self._row.get(c) for c in self._cols]


class Session:
    """Mimics the bits of ``neo4j.Session`` our codebase touches."""

    def __init__(self, driver: "Driver", graph_name: str, schema: str | None):
        self._driver = driver
        self._graph_name = graph_name
        self._schema = schema
        self._conn = driver._connect()
        with self._conn.cursor() as cur:
            cur.execute("SET search_path TO ag_catalog, public")
            if schema:
                cur.execute(f"SET search_path TO {schema}, ag_catalog, public")
            # HNSW recall knob — pgvector defaults to ef_search=40,
            # which under-recalls borderline cosine matches. 200 trades
            # ~2x query time for materially better recall@k on the
            # ~1500-vector side tables we use; revisit if HNSW indexes
            # grow into the 100k-vector range.
            cur.execute("SET hnsw.ef_search = 200")
        # Load AGE per-session (required by some AGE versions even when
        # shared_preload_libraries=age is set globally).
        with self._conn.cursor() as cur:
            cur.execute("LOAD 'age'")

    def run(
        self,
        cypher: str,
        parameters: Optional[Mapping[str, Any]] = None,
        *,
        columns: Optional[list[str]] = None,
        **kwargs,
    ) -> Result:
        """Execute a Cypher statement and return a Result.

        ``parameters`` may be passed as a dict OR as keyword args (for
        neo4j-style ``session.run(q, name='x')``).
        """
        params = dict(parameters) if parameters else {}
        params.update(kwargs)

        # Sanity guard against APIs we won't translate silently.
        if "db.index.vector.query" in cypher:
            raise UnsupportedFeature(
                "Vector index queries (db.index.vector.queryNodes/"
                "queryRelationships) must use session.vec_query()."
            )
        if "gds." in cypher:
            raise UnsupportedFeature(
                "GDS calls (gds.*) are unsupported; use "
                "session.pagerank() for personalized PageRank."
            )

        cols = columns or infer_columns(cypher)
        col_decl = ", ".join(f"{c} agtype" for c in cols)

        # Strip trailing ORDER BY / SKIP / LIMIT off the Cypher — AGE
        # doesn't accept them inside cypher() and we reattach them as
        # outer SQL clauses on the wrapper SELECT. The moved tail may
        # reference Cypher parameters like ``LIMIT $k``; we resolve
        # those against the params dict and inline as literals (safe
        # because the params dict was already serialized to JSONB
        # and AGE will substitute the inner references the same way).
        cypher_body, outer_tail = _extract_outer_tail(cypher)
        if outer_tail and "$" in outer_tail:
            outer_tail = _resolve_cypher_params(outer_tail, params)

        # AGE Cypher params go in as a single JSONB literal cast to
        # agtype. psycopg uses %s for parameter binding; AGE uses
        # $name inside the Cypher source itself (substituted from the
        # JSONB map by AGE, not psycopg).
        params_json = json.dumps(params, default=_json_default)
        wrapped = (
            f"SELECT * FROM cypher('{self._graph_name}', $cypher$ "
            f"{cypher_body} "
            f"$cypher$, %s::agtype) AS ({col_decl}){outer_tail}"
        )

        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(wrapped, (params_json,))
            try:
                raw = cur.fetchall()
            except psycopg.ProgrammingError:
                raw = []
        self._conn.commit()

        rows = [{c: parse_agtype(r[c]) for c in cols} for r in raw]
        return Result(rows, cols)

    def _resolve_schema(self) -> str:
        """Return the schema we route pgvector reads/writes into."""
        return (
            self._schema
            or self._driver._default_schema
            or self._graph_name
        )

    # ── Vector-index replacement ──────────────────────────────────
    def vec_query(
        self,
        table: str,
        emb: Sequence[float],
        k: int,
        *,
        min_score: Optional[float] = None,
    ) -> list[tuple[int, float]]:
        """Return ``[(vertex_id, similarity_score)]`` for the top-k
        closest rows in the named pgvector side table (e.g.
        ``'entity_canon_emb'``). ``score`` is cosine similarity
        (``1 - cosine_distance``)."""
        emb_lit = "[" + ",".join(f"{x:.7f}" for x in emb) + "]"
        schema = self._resolve_schema()
        sql = (
            f"SELECT vertex_id, 1 - (emb <=> %s::vector) AS score "
            f'FROM "{schema}".{table} '
            f"ORDER BY emb <=> %s::vector LIMIT %s"
        )
        with self._conn.cursor() as cur:
            cur.execute(sql, (emb_lit, emb_lit, k))
            rows = cur.fetchall()
        out = [(int(vid), float(s)) for vid, s in rows]
        if min_score is not None:
            out = [r for r in out if r[1] >= min_score]
        return out

    def vec_query_edges(
        self,
        table: str,
        emb: Sequence[float],
        k: int,
        *,
        min_score: Optional[float] = None,
    ) -> list[tuple[int, float]]:
        """Same as ``vec_query`` but for edge-property side tables
        (e.g. ``'supersedes_rationale_emb'``). Key column is
        ``edge_id``."""
        emb_lit = "[" + ",".join(f"{x:.7f}" for x in emb) + "]"
        schema = self._resolve_schema()
        sql = (
            f"SELECT edge_id, 1 - (emb <=> %s::vector) AS score "
            f'FROM "{schema}".{table} '
            f"ORDER BY emb <=> %s::vector LIMIT %s"
        )
        with self._conn.cursor() as cur:
            cur.execute(sql, (emb_lit, emb_lit, k))
            rows = cur.fetchall()
        out = [(int(eid), float(s)) for eid, s in rows]
        if min_score is not None:
            out = [r for r in out if r[1] >= min_score]
        return out

    # ── Embedding side-table writes ─────────────────────────────────
    def upsert_vertex_emb(
        self, table: str, vertex_id: int, emb: Sequence[float]
    ) -> None:
        """Insert or update an embedding for a vertex in the named
        pgvector side table (e.g. 'entity_canon_emb'). Idempotent."""
        if emb is None:
            return
        emb_lit = "[" + ",".join(f"{x:.7f}" for x in emb) + "]"
        schema = self._resolve_schema()
        with self._conn.cursor() as cur:
            cur.execute(
                f'INSERT INTO "{schema}".{table} (vertex_id, emb) '
                f'VALUES (%s, %s::vector) '
                f'ON CONFLICT (vertex_id) DO UPDATE SET emb = EXCLUDED.emb',
                (vertex_id, emb_lit),
            )
        self._conn.commit()

    def upsert_edge_emb(
        self, table: str, edge_id: int, emb: Sequence[float]
    ) -> None:
        """Same as ``upsert_vertex_emb`` for edge-property side tables
        (Phase 14 rationale embeddings)."""
        if emb is None:
            return
        emb_lit = "[" + ",".join(f"{x:.7f}" for x in emb) + "]"
        schema = self._resolve_schema()
        with self._conn.cursor() as cur:
            cur.execute(
                f'INSERT INTO "{schema}".{table} (edge_id, emb) '
                f'VALUES (%s, %s::vector) '
                f'ON CONFLICT (edge_id) DO UPDATE SET emb = EXCLUDED.emb',
                (edge_id, emb_lit),
            )
        self._conn.commit()

    # ── Personalized PageRank (client-side networkx) ──────────────
    def pagerank(
        self,
        seeds: Sequence[int],
        *,
        edge_query: str,
        edge_params: Optional[Mapping[str, Any]] = None,
        damping: float = 0.85,
        max_iter: int = 50,
    ) -> dict[int, float]:
        """Run personalized PageRank over the edges yielded by
        ``edge_query``. The query must RETURN exactly two columns:
        ``src_id`` and ``dst_id`` (both ``agtype`` integers).

        Returns ``{vertex_id: score}``.
        """
        import networkx as nx

        rows = self.run(
            edge_query, parameters=edge_params or {}, columns=["src_id", "dst_id"]
        ).data()
        g = nx.DiGraph()
        for row in rows:
            src, dst = int(row["src_id"]), int(row["dst_id"])
            g.add_edge(src, dst)
        if not g.number_of_nodes():
            return {}

        personalization = {n: 0.0 for n in g.nodes()}
        for s in seeds:
            if s in personalization:
                personalization[s] = 1.0
        # Renormalize if no seeds matched (avoid networkx error)
        if not any(personalization.values()):
            personalization = None

        scores = nx.pagerank(
            g, alpha=damping, personalization=personalization, max_iter=max_iter
        )
        return scores

    # ── Plumbing ──────────────────────────────────────────────────
    def close(self) -> None:
        if self._conn and not self._conn.closed:
            self._conn.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _json_default(o: Any) -> Any:
    """JSON encoder helper for embeddings (numpy / lists)."""
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _resolve_cypher_params(tail: str, params: Mapping[str, Any]) -> str:
    """Replace ``$param_name`` references in the moved-tail with their
    resolved literal values. Used because the outer SELECT can't see
    AGE's Cypher parameter scope."""
    def _sub(m: re.Match) -> str:
        name = m.group(1)
        if name not in params:
            return m.group(0)  # leave unresolved; will error later
        v = params[name]
        if isinstance(v, (int, float)):
            return str(v)
        if isinstance(v, str):
            return "'" + v.replace("'", "''") + "'"
        # lists / dicts not supported here — they don't make sense in
        # ORDER BY / LIMIT / SKIP context
        return m.group(0)
    return re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", _sub, tail)


def _extract_outer_tail(cypher: str) -> tuple[str, str]:
    """Split a Cypher string into ``(body, outer_tail)`` where
    ``outer_tail`` is the ORDER BY / SKIP / LIMIT suffix moved to the
    wrapper SELECT, and ``body`` is the Cypher with that suffix
    removed.

    AGE 1.5 doesn't accept these clauses inside the ``cypher()``
    function body; they must appear on the outer SELECT.

    **Convention for callers:** ORDER BY expressions in the moved tail
    must reference the RETURN aliases of the inner Cypher, not the
    internal pattern variables. Example:

        # WRONG (used to work on neo4j):
        ... RETURN c.observed_at AS observed_at ORDER BY c.observed_at

        # RIGHT (works on AGE):
        ... RETURN c.observed_at AS observed_at ORDER BY observed_at

    Because the outer SELECT has no way to see the inner variable ``c``.
    """
    text = cypher.rstrip().rstrip(";").rstrip()
    m = _TAIL_RE.search(text)
    if not m:
        return cypher, ""
    order_by, skip, limit = m.group(1), m.group(2), m.group(3)
    if not any((order_by, skip, limit)):
        return cypher, ""
    parts = []
    if order_by:
        parts.append(order_by.strip())
    if skip:
        parts.append(skip.strip())
    if limit:
        parts.append(limit.strip())
    tail = " " + " ".join(parts) if parts else ""
    body = text[: m.start()].rstrip()
    return body, tail


# ────────────────────────────────────────────────────────────────────
#  Driver — matches ``neo4j.GraphDatabase.driver`` factory
# ────────────────────────────────────────────────────────────────────

class Driver:
    def __init__(
        self,
        dsn: str,
        *,
        default_graph: str = "driftgraph",
        default_schema: Optional[str] = None,
    ):
        self.dsn = dsn
        self._default_graph = default_graph
        self._default_schema = default_schema

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=False)

    def session(
        self,
        *,
        database: Optional[str] = None,  # neo4j compat, used as schema name
        graph: Optional[str] = None,
        schema: Optional[str] = None,
    ) -> Session:
        return Session(
            self,
            graph_name=graph or self._default_graph,
            schema=schema or database or self._default_schema,
        )

    def verify_connectivity(self) -> None:
        """Mirrors ``neo4j.Driver.verify_connectivity``: open + close a
        cheap session to confirm the substrate is reachable and AGE is
        loaded."""
        with self.session() as s:
            with s._conn.cursor() as cur:
                cur.execute("SELECT 1")

    def close(self) -> None:
        # nothing pooled at the driver level for now
        pass

    def __enter__(self) -> "Driver":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class GraphDatabase:
    """Drop-in replacement for ``neo4j.GraphDatabase`` for the methods
    our codebase uses."""

    @staticmethod
    def driver(uri: str, auth: Optional[tuple[str, str]] = None, **kwargs) -> Driver:
        # neo4j-style uri like ``bolt://host:port`` is rewritten to a
        # psycopg DSN. Or accept a postgresql:// DSN directly.
        if uri.startswith("postgresql://") or uri.startswith("postgres://"):
            dsn = uri
        else:
            # Best-effort: assume user is migrating call sites and the
            # uri is the legacy neo4j string; fall back to env DSN.
            dsn = os.environ.get("DRIFTGRAPH_DB_URL")
            if not dsn:
                raise ValueError(
                    f"Non-postgres URI {uri!r} requires DRIFTGRAPH_DB_URL env var."
                )
        if auth:
            user, password = auth
            # Inject credentials only if the DSN doesn't already have them
            if "@" not in dsn:
                proto, rest = dsn.split("://", 1)
                dsn = f"{proto}://{user}:{password}@{rest}"
        return Driver(dsn, **kwargs)
