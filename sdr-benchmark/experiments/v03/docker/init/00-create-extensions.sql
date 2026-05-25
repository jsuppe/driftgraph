-- Initialize the Driftgraph substrate database with both extensions
-- the runtime requires. Runs once when the data dir is first created.
--
-- Apache AGE — the graph query layer (openCypher subset on top of
-- Postgres). LOAD before any AGE function is callable in a session;
-- the docker entrypoint runs this against the default database so
-- the extension is registered.
CREATE EXTENSION IF NOT EXISTS age;

-- pgvector — vector similarity (HNSW + IVFFlat indexes). Used for
-- both node-property and edge-property vector recall in Driftgraph
-- (claim subject/object, episode text, edge rationale_emb).
CREATE EXTENSION IF NOT EXISTS vector;

-- Sanity log so the docker startup output makes this visible.
DO $$
BEGIN
    RAISE NOTICE 'Driftgraph substrate ready: age + pgvector installed in % database', current_database();
END $$;
