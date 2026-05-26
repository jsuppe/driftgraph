# Postgres 16 + pgvector + Apache AGE — the Driftgraph substrate.
#
# Base: pgvector/pgvector:pg16 already includes pgvector. We compile
# Apache AGE on top because there's no combined upstream image and
# AGE doesn't publish a binary for Postgres 16 in a way that mixes
# cleanly with pgvector.
#
# AGE pin: release/PG16/1.5.0 — most recent stable PG16 tag at the
# time of this build. Update by bumping AGE_REF below.

FROM pgvector/pgvector:pg16

ARG AGE_REF=release/PG16/1.5.0
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
       build-essential \
       git \
       flex \
       bison \
       postgresql-server-dev-16 \
       ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN git clone --depth 1 --branch "${AGE_REF}" https://github.com/apache/age.git age
WORKDIR /build/age
RUN make PG_CONFIG=/usr/bin/pg_config && make install PG_CONFIG=/usr/bin/pg_config

# Cleanup build tools to keep the image lean (kept ~100 MB total).
RUN apt-get purge -y --auto-remove build-essential git flex bison postgresql-server-dev-16 \
  && rm -rf /build /var/lib/apt/lists/*

# AGE requires its shared library to be preloaded.
RUN echo "shared_preload_libraries = 'age'" >> /usr/share/postgresql/postgresql.conf.sample

# init scripts in /docker-entrypoint-initdb.d run once on first start
COPY init/ /docker-entrypoint-initdb.d/

# Default port; docker-compose maps it to host
EXPOSE 5432
