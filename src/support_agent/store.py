"""Postgres + pgvector: one table holds text, URL, section path, vector and a tsvector,
so vector, keyword and hybrid search all run against the same rows."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import DATABASE_URL, RRF_K


def _f(x) -> float:
    """pgvector returns NaN cosine for an all-zero query vector (no known words): treat as 0."""
    x = float(x) if x is not None else 0.0
    return 0.0 if math.isnan(x) else x


@dataclass
class Hit:
    chunk_id: str
    url: str
    section: str
    content: str
    score: float          # vector cosine similarity (0 when the hit came only from keyword search)
    rank_score: float     # what the list is ordered by (cosine, ts_rank or RRF)


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS chunks;
CREATE TABLE chunks (
  id BIGSERIAL PRIMARY KEY,
  chunk_id TEXT UNIQUE NOT NULL,
  url TEXT NOT NULL,
  title TEXT NOT NULL,
  section TEXT NOT NULL,
  content TEXT NOT NULL,
  meta JSONB NOT NULL DEFAULT '{}',
  embedding vector(%(dim)s),
  tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', section), 'A') || to_tsvector('english', content)) STORED
);
CREATE INDEX chunks_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
"""


class Store:
    def __init__(self, url: str = DATABASE_URL):
        self.conn = psycopg.connect(url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

    def reset(self, dim: int):
        self.conn.execute(SCHEMA % {"dim": int(dim)})
        register_vector(self.conn)

    def insert(self, chunks, vecs: np.ndarray):
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (chunk_id,url,title,section,content,meta,embedding) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                [(c.chunk_id, c.url, c.title, c.section, c.content, json.dumps(c.meta), v)
                 for c, v in zip(chunks, vecs, strict=True)])

    def count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def vector(self, qvec: np.ndarray, k: int) -> list[Hit]:
        rows = self.conn.execute(
            "SELECT chunk_id,url,section,content, 1 - (embedding <=> %s) AS sim FROM chunks "
            "ORDER BY embedding <=> %s LIMIT %s", (qvec, qvec, k)).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], _f(r[4]), _f(r[4])) for r in rows]

    def keyword(self, query: str, k: int) -> list[Hit]:
        # websearch_to_tsquery ANDs terms; fall back to OR so long questions still match.
        sql = ("SELECT chunk_id,url,section,content, ts_rank_cd(tsv, q) AS r FROM chunks, {q} "
               "WHERE tsv @@ q ORDER BY r DESC LIMIT %s")
        rows = self.conn.execute(sql.format(q="websearch_to_tsquery('english', %s) q"), (query, k)).fetchall()
        if len(rows) < k:
            or_q = " | ".join(t for t in self._terms(query))
            if or_q:
                more = self.conn.execute(sql.format(q="to_tsquery('english', %s) q"), (or_q, k)).fetchall()
                seen = {r[0] for r in rows}
                rows += [r for r in more if r[0] not in seen][: k - len(rows)]
        return [Hit(r[0], r[1], r[2], r[3], 0.0, float(r[4])) for r in rows]

    def _terms(self, query: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT lexeme FROM unnest(to_tsvector('english', %s)) ", (query,)).fetchall()
        return [r[0].replace("'", "") for r in rows if r[0].isalnum()]

    def cosine_for(self, qvec: np.ndarray, chunk_ids: list[str]) -> dict[str, float]:
        if not chunk_ids:
            return {}
        rows = self.conn.execute("SELECT chunk_id, 1 - (embedding <=> %s) FROM chunks WHERE chunk_id = ANY(%s)",
                                 (qvec, chunk_ids)).fetchall()
        return {r[0]: _f(r[1]) for r in rows}

    def hybrid(self, query: str, qvec: np.ndarray, k: int, pool: int = 30) -> list[Hit]:
        """Reciprocal rank fusion of vector and keyword lists (scores aren't comparable, ranks are)."""
        v, kw = self.vector(qvec, pool), self.keyword(query, pool)
        fused: dict[str, float] = {}
        by_id: dict[str, Hit] = {}
        for lst in (v, kw):
            for rank, h in enumerate(lst):
                fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
                by_id.setdefault(h.chunk_id, h)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        sims = self.cosine_for(qvec, top)
        return [Hit(by_id[c].chunk_id, by_id[c].url, by_id[c].section, by_id[c].content,
                    sims.get(c, 0.0), fused[c]) for c in top]

    def get(self, chunk_id: str) -> Hit | None:
        r = self.conn.execute("SELECT chunk_id,url,section,content FROM chunks WHERE chunk_id=%s",
                              (chunk_id,)).fetchone()
        return Hit(r[0], r[1], r[2], r[3], 0.0, 0.0) if r else None
