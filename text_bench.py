#!/usr/bin/env python3
# Copyright (c) 2026 VillageSQL Contributors
# SPDX-License-Identifier: Apache-2.0
"""
text_bench.py: full-text and hybrid search, ranking quality against relevance
judgments, build time, and query QPS/latency, for engines on the same
mysql-family server (VillageSQL, MySQL, MariaDB).

Datasets are BEIR collections (corpus, queries, judgments), downloaded once to
.datasets/beir/<name>/. Each document is indexed as one text, title and body
joined, as BM25 "flat" baselines do. Every query of the test split runs as a
top-k search; the ranking is scored against the judgments:

  ndcg@10     normalized discounted cumulative gain of the first 10 results,
              with the judged relevance as gain
  recall@k    the share of a query's relevant documents in its top k

averaged over the queries. As in BEIR's evaluation, a result that is the
query itself (the same id, as in quora and arguana, whose queries are also
documents) is dropped before scoring. Latency is per query, measured on one
connection (single client); QPS = queries / their total time.

Every profile indexes the same text: documents are cut to --doc-bytes (by
default the most vsql_textsearch's DOC type holds), so the engines see the
same words. The plan of the first query is printed (EXPLAIN FORMAT=TREE), so
the output shows which index served it.

With --embeddings cohere-v3 the collection comes from Cohere's BEIR release
(huggingface.co/datasets/CohereLabs/beir-embed-english-v3), downloaded once to
.datasets/beir-cohere-v3/<name>/: the same documents, queries and judgments,
with an embed-english-v3 vector (1024 dimensions) for every document and
query. No embedding is computed here. The run also prints the ndcg@10 and
recall@k of exact cosine search over those vectors, computed client-side, as
the reference for the vector and hybrid modes.

Profiles (TEXT_PROFILES) declare each engine's SQL surface:

  vsql_textsearch  VillageSQL DOC column + vsql_textsearch bm25 index (start
                   the server with EXTENSIONS=vsql_textsearch). The index must
                   exist before the rows (incremental only).
  mysql_fts        the built-in InnoDB FULLTEXT index, natural language mode,
                   ordered by relevance. Built after the load by default.
  vsql_hybrid      one VillageSQL table with a DOC column (bm25 index) and an
                   SVECTOR column (HNSW index, cosine); needs --embeddings and
                   EXTENSIONS="vsql_textsearch vsql_vector". Both indexes exist
                   before the rows (incremental only). --mode picks the search:
                     bm25    ORDER BY bm25_distance(...) LIMIT k
                     vector  ORDER BY COSINE_DISTANCE(...) LIMIT k
                     hybrid  the top --candidates of each, fused with
                             reciprocal rank fusion: a document scores
                             sum(1 / (--rrf-k + rank)) over the lists it is in.
                             Each list is ranked by its distance, selected
                             with the id (--rank-by distance, the default),
                             or numbered in the order the search returned it
                             (--rank-by scan), which relies on the derived
                             table keeping that order. --rank-by score ranks
                             the bm25 list by bm25_score(id, query), which
                             returns the score the scan recorded instead of
                             recomputing it (vsql_textsearch with bm25_score)
                     all     the three in turn, on the same table (default)
  pgvector_hybrid  the same searches on PostgreSQL (start_postgres.sh, pass
                   psql as --mysql): a text column with a generated tsvector
                   (english configuration, GIN index) and a vector column
                   (pgvector HNSW, cosine). --mode text ranks the documents
                   that share a term with the query by ts_rank; PostgreSQL has
                   no bm25. pgvector's HNSW scan returns at most
                   hnsw.ef_search rows, so each search sets it to
                   max(LIMIT, --ef-search), the candidates vsql_vector
                   searches. Needs psycopg (pip install -r requirements.txt).
  pgtextsearch_hybrid  as pgvector_hybrid, with a pg_textsearch bm25 index
                   (english configuration, --k1, --b) in place of the
                   tsvector: --mode text is ORDER BY body <@> query LIMIT k.
                   Start PostgreSQL with PG_EXTENSION="vector pg_textsearch".

The engines analyze text differently (stemming, stop words, minimum token
length), and their ranking functions differ; the run reports the settings that
decide them.
"""
import argparse
import glob
import json
import math
import os
import statistics
import sys
import time
import urllib.request
import zipfile

import harness_core as core

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
BEIR_DIR = os.path.join(core.DATASET_DIR, "beir")
# Small BEIR collections first; any BEIR name with a test split works.
BEIR_DATASETS = ["scifact", "nfcorpus", "fiqa", "arguana", "scidocs",
                 "trec-covid", "quora"]

# Cohere's BEIR release with precomputed embeddings (--embeddings cohere-v3).
COHERE_REPO = "CohereLabs/beir-embed-english-v3"
COHERE_DIR = os.path.join(core.DATASET_DIR, "beir-cohere-v3")
HF_API_URL = "https://huggingface.co/api/datasets/{repo}"
HF_FILE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

# The longest DOC(n) vsql_textsearch accepts, in bytes.
DOC_MAX_BYTES = 12000

# PostgreSQL: the query text as a tsquery matching any of its terms.
_TSQ = ("(SELECT string_agg(quote_literal(l), ' | ')::tsquery "
        "FROM unnest(tsvector_to_array(to_tsvector('english', %s))) l)")

def _pg_hybrid(vec_d, text_d, text_where=""):
    """The hybrid queries for PostgreSQL, given the vector and text distance
    expressions (each takes one %s) and an optional text filter."""
    by_distance = (
        "WITH v AS ("
        "  SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM ("
        f"    SELECT id, {vec_d} AS d FROM t ORDER BY {vec_d} LIMIT %s) x),"
        " b AS ("
        "  SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM ("
        f"    SELECT id, {text_d} AS d FROM t {text_where} ORDER BY {text_d} LIMIT %s) y)"
        " SELECT id FROM (SELECT id, r FROM v UNION ALL SELECT id, r FROM b) u"
        " GROUP BY id ORDER BY SUM(1.0 / (%s + r)) DESC, id LIMIT %s")
    by_scan = (
        "WITH v AS ("
        "  SELECT id, ROW_NUMBER() OVER () AS r FROM ("
        f"    SELECT id FROM t ORDER BY {vec_d} LIMIT %s) x),"
        " b AS ("
        "  SELECT id, ROW_NUMBER() OVER () AS r FROM ("
        f"    SELECT id FROM t {text_where} ORDER BY {text_d} LIMIT %s) y)"
        " SELECT id FROM (SELECT id, r FROM v UNION ALL SELECT id, r FROM b) u"
        " GROUP BY id ORDER BY SUM(1.0 / (%s + r)) DESC, id LIMIT %s")
    return by_distance, by_scan


_PGTS_HYBRID, _PGTS_HYBRID_SCAN = _pg_hybrid("emb <=> %s::vector", "body <@> %s")

TEXT_PROFILES = {
    "vsql_textsearch": {
        "extension": "vsql_textsearch",
        "doc_column": True,
        # k1 and b are quoted: the WITH clause keeps them as strings.
        "table_ddl": ("CREATE TABLE t (id INT PRIMARY KEY, body DOC({doc_bytes}) NOT NULL, "
                      "INDEX idx (body) USING EXTENDED(vsql_textsearch.bm25) "
                      "WITH ({options}))"),
        "options": {"analyzer": "'{analyzer}'", "k1": "'{k1}'", "b": "'{b}'"},
        "index_mode": "incremental",
        "query_sql": "SELECT id FROM t ORDER BY bm25_distance(body, %s) LIMIT %s",
        "query_args": 1,
        "config_vars": [],
    },
    "mysql_fts": {
        "extension": None,
        "table_ddl": "CREATE TABLE t (id INT PRIMARY KEY, body MEDIUMTEXT NOT NULL) ENGINE=InnoDB",
        "index_ddl": "ALTER TABLE t ADD FULLTEXT INDEX ft (body)",
        "index_mode": "post",
        "query_sql": ("SELECT id FROM t "
                      "WHERE MATCH(body) AGAINST(%s IN NATURAL LANGUAGE MODE) "
                      "ORDER BY MATCH(body) AGAINST(%s IN NATURAL LANGUAGE MODE) DESC "
                      "LIMIT %s"),
        "query_args": 2,
        "config_vars": ["innodb_ft_min_token_size", "innodb_ft_max_token_size",
                        "innodb_ft_enable_stopword", "ngram_token_size"],
    },
    # PostgreSQL text search alone (start_postgres.sh with
    # PG_EXTENSION="vector pg_textsearch"; pass psql as --mysql).
    "pg_textsearch": {
        "client": "psql",
        "table_ddl": "CREATE TABLE t (id int PRIMARY KEY, body text NOT NULL)",
        "index_ddl": ("CREATE INDEX t_bm25 ON t USING bm25 (body) "
                      "WITH (text_config = 'english', k1 = {k1}, b = {b})"),
        "index_mode": "incremental",
        "query_sql": "SELECT id FROM t ORDER BY body <@> %s LIMIT %s",
        "query_args": 1,
        "config_vars": [],
        "session_sql": ["SET enable_seqscan = off"],
    },
    "pg_fts": {
        "client": "psql",
        "table_ddl": ("CREATE TABLE t (id int PRIMARY KEY, body text NOT NULL, "
                      "tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED)"),
        "index_ddl": "CREATE INDEX t_tsv ON t USING gin (tsv)",
        "index_mode": "incremental",
        "query_sql": ("WITH q AS (SELECT " + _TSQ + " AS q) "
                      "SELECT id FROM t, q WHERE tsv @@ q.q "
                      "ORDER BY ts_rank(tsv, q.q) DESC, id LIMIT %s"),
        "query_args": 1,
        "config_vars": [],
        "session_sql": ["SET enable_seqscan = off"],
    },
    "vsql_hybrid": {
        "extension": "vsql_textsearch vsql_vector",
        "doc_column": True,
        "needs_embeddings": True,
        "table_ddl": ("CREATE TABLE t (id INT PRIMARY KEY, body DOC({doc_bytes}) NOT NULL, "
                      "emb SVECTOR({dim}) NOT NULL, "
                      "INDEX idx (body) USING EXTENDED(vsql_textsearch.bm25) "
                      "WITH ({options}))"),
        "options": {"analyzer": "'{analyzer}'", "k1": "'{k1}'", "b": "'{b}'"},
        # Created after CREATE TABLE and before the rows, as the vector tools do.
        "index_ddl": ("CREATE INDEX idx_v ON t (emb hnsw_cosine) USING EXTENDED(hnsw) "
                      "WITH (M = {M}, ef_construction = {efc})"),
        "index_mode": "incremental",
        "incremental_only": True,
        # Per mode: the SQL and the parameters it takes, from the query text
        # (text), the query vector literal (vec), --candidates (cand),
        # --rrf-k (rrf) and the result count (limit).
        "modes": {
            "bm25": ("SELECT id FROM t ORDER BY bm25_distance(body, %s) LIMIT %s",
                     ("text", "limit")),
            "vector": ("SELECT id FROM t ORDER BY COSINE_DISTANCE(emb, SVECTOR::FROM_STRING(%s)) LIMIT %s",
                       ("vec", "limit")),
            "hybrid": ("WITH v AS ("
                       "  SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM ("
                       "    SELECT id, COSINE_DISTANCE(emb, SVECTOR::FROM_STRING(%s)) AS d FROM t"
                       "    ORDER BY COSINE_DISTANCE(emb, SVECTOR::FROM_STRING(%s)) LIMIT %s) x),"
                       " b AS ("
                       "  SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM ("
                       "    SELECT id, bm25_distance(body, %s) AS d FROM t"
                       "    ORDER BY bm25_distance(body, %s) LIMIT %s) y)"
                       " SELECT id FROM (SELECT id, r FROM v UNION ALL SELECT id, r FROM b) u"
                       " GROUP BY id ORDER BY SUM(1.0 / (%s + r)) DESC, id LIMIT %s",
                       ("vec", "vec", "cand", "text", "text", "cand", "rrf", "limit")),
        },
        # hybrid with --rank-by score: the bm25 list is ranked by the score
        # its scan recorded for each row, looked up by primary key.
        "hybrid_by_score": ("WITH v AS ("
                            "  SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM ("
                            "    SELECT id, COSINE_DISTANCE(emb, SVECTOR::FROM_STRING(%s)) AS d FROM t"
                            "    ORDER BY COSINE_DISTANCE(emb, SVECTOR::FROM_STRING(%s)) LIMIT %s) x),"
                            " b AS ("
                            "  SELECT id, ROW_NUMBER() OVER (ORDER BY s DESC, id) AS r FROM ("
                            "    SELECT id, bm25_score(id, %s) AS s FROM t"
                            "    ORDER BY bm25_distance(body, %s) LIMIT %s) y)"
                            " SELECT id FROM (SELECT id, r FROM v UNION ALL SELECT id, r FROM b) u"
                            " GROUP BY id ORDER BY SUM(1.0 / (%s + r)) DESC, id LIMIT %s",
                            ("vec", "vec", "cand", "text", "text", "cand", "rrf", "limit")),
        # hybrid with --rank-by scan: each list is numbered in the order its
        # search returned it, without selecting the distance. SQL does not
        # promise that a derived table keeps that order.
        "hybrid_by_scan": ("WITH v AS ("
                           "  SELECT id, ROW_NUMBER() OVER () AS r FROM ("
                           "    SELECT id FROM t ORDER BY COSINE_DISTANCE(emb, SVECTOR::FROM_STRING(%s)) LIMIT %s) x),"
                           " b AS ("
                           "  SELECT id, ROW_NUMBER() OVER () AS r FROM ("
                           "    SELECT id FROM t ORDER BY bm25_distance(body, %s) LIMIT %s) y)"
                           " SELECT id FROM (SELECT id, r FROM v UNION ALL SELECT id, r FROM b) u"
                           " GROUP BY id ORDER BY SUM(1.0 / (%s + r)) DESC, id LIMIT %s",
                           ("vec", "cand", "text", "cand", "rrf", "limit")),
        "config_vars": [],
        "ef_var": "vsql_vector.ef_search",
    },
    "pgvector_hybrid": {
        "client": "psql",
        "needs_embeddings": True,
        "table_ddl": ("CREATE TABLE t (id int PRIMARY KEY, body text NOT NULL, "
                      "tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED, "
                      "emb vector({dim}) NOT NULL)"),
        "index_ddl": ("CREATE INDEX t_tsv ON t USING gin (tsv); "
                      "CREATE INDEX t_emb ON t USING hnsw (emb vector_cosine_ops) "
                      "WITH (m = {M}, ef_construction = {efc})"),
        "index_mode": "incremental",
        "incremental_only": True,
        # The query text as a tsquery that matches any of its terms.
        "modes": {
            "text": ("WITH q AS (SELECT " + _TSQ + " AS q) "
                     "SELECT id FROM t, q WHERE tsv @@ q.q "
                     "ORDER BY ts_rank(tsv, q.q) DESC, id LIMIT %s",
                     ("text", "limit")),
            "vector": ("SELECT id FROM t ORDER BY emb <=> %s::vector LIMIT %s",
                       ("vec", "limit")),
            "hybrid": ("WITH q AS (SELECT " + _TSQ + " AS q),"
                       " v AS ("
                       "  SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM ("
                       "    SELECT id, emb <=> %s::vector AS d FROM t"
                       "    ORDER BY emb <=> %s::vector LIMIT %s) x),"
                       " b AS ("
                       "  SELECT id, ROW_NUMBER() OVER (ORDER BY d, id) AS r FROM ("
                       "    SELECT id, -ts_rank(tsv, q.q) AS d FROM t, q"
                       "    WHERE tsv @@ q.q ORDER BY d LIMIT %s) y)"
                       " SELECT id FROM (SELECT id, r FROM v UNION ALL SELECT id, r FROM b) u"
                       " GROUP BY id ORDER BY SUM(1.0 / (%s + r)) DESC, id LIMIT %s",
                       ("text", "vec", "vec", "cand", "cand", "rrf", "limit")),
        },
        "hybrid_by_scan": ("WITH q AS (SELECT " + _TSQ + " AS q),"
                           " v AS ("
                           "  SELECT id, ROW_NUMBER() OVER () AS r FROM ("
                           "    SELECT id FROM t ORDER BY emb <=> %s::vector LIMIT %s) x),"
                           " b AS ("
                           "  SELECT id, ROW_NUMBER() OVER () AS r FROM ("
                           "    SELECT id FROM t, q WHERE tsv @@ q.q"
                           "    ORDER BY ts_rank(tsv, q.q) DESC LIMIT %s) y)"
                           " SELECT id FROM (SELECT id, r FROM v UNION ALL SELECT id, r FROM b) u"
                           " GROUP BY id ORDER BY SUM(1.0 / (%s + r)) DESC, id LIMIT %s",
                           ("text", "vec", "cand", "cand", "rrf", "limit")),
        "config_vars": [],
        "ef_var": "hnsw.ef_search",
        # The HNSW scan returns at most ef_search rows.
        "ef_is_cap": True,
        # On a small table the planner prefers a sequential scan (exact
        # vector search, no GIN index); this measures the index paths.
        "session_sql": ["SET enable_seqscan = off"],
    },
    "pgtextsearch_hybrid": {
        "client": "psql",
        "needs_embeddings": True,
        "table_ddl": ("CREATE TABLE t (id int PRIMARY KEY, body text NOT NULL, "
                      "emb vector({dim}) NOT NULL)"),
        "index_ddl": ("CREATE INDEX t_bm25 ON t USING bm25 (body) "
                      "WITH (text_config = 'english', k1 = {k1}, b = {b}); "
                      "CREATE INDEX t_emb ON t USING hnsw (emb vector_cosine_ops) "
                      "WITH (m = {M}, ef_construction = {efc})"),
        "index_mode": "incremental",
        "incremental_only": True,
        "modes": {
            "text": ("SELECT id FROM t ORDER BY body <@> %s LIMIT %s",
                     ("text", "limit")),
            "vector": ("SELECT id FROM t ORDER BY emb <=> %s::vector LIMIT %s",
                       ("vec", "limit")),
            "hybrid": (_PGTS_HYBRID,
                       ("vec", "vec", "cand", "text", "text", "cand", "rrf", "limit")),
        },
        "hybrid_by_scan": (_PGTS_HYBRID_SCAN,
                           ("vec", "cand", "text", "cand", "rrf", "limit")),
        "config_vars": [],
        "ef_var": "hnsw.ef_search",
        "ef_is_cap": True,
        "session_sql": ["SET enable_seqscan = off"],
    },
}



def load_beir(name):
    """Returns (docs, queries, qrels): docs is a list of (doc_id, text),
    queries a dict query_id -> text for the queries of the test split, and
    qrels a dict query_id -> {doc_id: relevance} (relevance > 0 only)."""
    root = os.path.join(BEIR_DIR, name)
    if not os.path.isdir(root):
        os.makedirs(BEIR_DIR, exist_ok=True)
        zpath = os.path.join(BEIR_DIR, f"{name}.zip")
        if not os.path.exists(zpath):
            url = BEIR_URL.format(name=name)
            print(f"downloading {url} ...", file=sys.stderr)
            urllib.request.urlretrieve(url, zpath + ".part")
            os.replace(zpath + ".part", zpath)
        # The archive holds one directory, <name>/.
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                if member.startswith("/") or ".." in member.split("/"):
                    raise SystemExit(f"unsafe path in {zpath}: {member}")
            z.extractall(BEIR_DIR)

    docs = []
    with open(os.path.join(root, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            title = d.get("title") or ""
            text = d.get("text") or ""
            docs.append((d["_id"], f"{title} {text}".strip()))

    qrels = {}
    with open(os.path.join(root, "qrels", "test.tsv"), encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            qid, did, rel = line.rstrip("\n").split("\t")
            if int(rel) > 0:
                qrels.setdefault(qid, {})[did] = int(rel)

    queries = {}
    with open(os.path.join(root, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] in qrels:
                queries[q["_id"]] = q["text"]
    return docs, queries, qrels


def load_beir_cohere(name):
    """As load_beir, from Cohere's BEIR release. Returns (docs, queries, qrels,
    doc_vecs, query_vecs): doc_vecs a float32 array, one row per document in
    docs' order, and query_vecs a dict query_id -> float32 vector."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("--embeddings cohere-v3 needs pyarrow "
                         "(pip install -r requirements.txt)")
    import numpy as np

    root = os.path.join(COHERE_DIR, name)
    done = os.path.join(root, ".complete")
    if not os.path.exists(done):
        with urllib.request.urlopen(HF_API_URL.format(repo=COHERE_REPO)) as r:
            files = [s["rfilename"] for s in json.load(r)["siblings"]]
        wanted = sorted(f for f in files
                        if f.startswith(f"{name}/corpus/") and f.endswith(".parquet"))
        if not wanted:
            raise SystemExit(f"{COHERE_REPO} has no corpus for '{name}'")
        for split in (f"{name}/queries/test.parquet", f"{name}/qrels/test.parquet"):
            if split not in files:
                raise SystemExit(f"{COHERE_REPO} has no test split for '{name}'")
            wanted.append(split)
        for path in wanted:
            if path.startswith("/") or ".." in path.split("/"):
                raise SystemExit(f"unsafe path in {COHERE_REPO}: {path}")
            dest = os.path.join(COHERE_DIR, path)
            if os.path.exists(dest):
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            url = HF_FILE_URL.format(repo=COHERE_REPO, path=path)
            print(f"downloading {url} ...", file=sys.stderr)
            urllib.request.urlretrieve(url, dest + ".part")
            os.replace(dest + ".part", dest)
        open(done, "w").close()

    def vectors(table):
        col = table.column("emb").combine_chunks()
        return col.flatten().to_numpy().astype(np.float32).reshape(len(col), -1)

    docs, vec_parts = [], []
    for path in sorted(glob.glob(os.path.join(root, "corpus", "*.parquet"))):
        t = pq.read_table(path, columns=["_id", "title", "text", "emb"])
        for did, title, text in zip(t.column("_id").to_pylist(),
                                    t.column("title").to_pylist(),
                                    t.column("text").to_pylist()):
            docs.append((did, f"{title or ''} {text or ''}".strip()))
        vec_parts.append(vectors(t))
    doc_vecs = np.concatenate(vec_parts)

    qrels = {}
    t = pq.read_table(os.path.join(root, "qrels", "test.parquet"))
    for qid, did, rel in zip(t.column("query_id").to_pylist(),
                             t.column("corpus_id").to_pylist(),
                             t.column("score").to_pylist()):
        if int(rel) > 0:
            qrels.setdefault(qid, {})[did] = int(rel)

    queries, query_vecs = {}, {}
    t = pq.read_table(os.path.join(root, "queries", "test.parquet"),
                      columns=["_id", "text", "emb"])
    for qid, text, vec in zip(t.column("_id").to_pylist(),
                              t.column("text").to_pylist(), vectors(t)):
        if qid in qrels:
            queries[qid] = text
            query_vecs[qid] = vec
    return docs, queries, qrels, doc_vecs, query_vecs


def exact_cosine_top(doc_vecs, qvec, n):
    """Indexes of the n documents nearest to qvec by cosine, nearest first."""
    import numpy as np
    # Some numpy builds raise spurious floating-point flags in matmul.
    with np.errstate(all="ignore"):
        s = doc_vecs @ (qvec / np.linalg.norm(qvec))
    n = min(n, len(s))
    top = np.argpartition(-s, n - 1)[:n]
    return top[np.argsort(-s[top], kind="stable")]


def cut_utf8(text, max_bytes):
    """text cut to at most max_bytes of UTF-8, at a character boundary."""
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text, False
    return b[:max_bytes].decode("utf-8", errors="ignore"), True


def ndcg_at(ranked, rels, n):
    """nDCG@n with the judged relevance as gain (as trec_eval's ndcg_cut)."""
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:n]))
    ideal = sorted(rels.values(), reverse=True)[:n]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at(ranked, rels, n):
    if not rels:
        return 0.0
    return len(set(ranked[:n]) & set(rels)) / len(rels)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=TEXT_PROFILES, default="vsql_textsearch")
    ap.add_argument("--dataset", default="scifact",
                    help=f"BEIR dataset name (e.g. {', '.join(BEIR_DATASETS)})")
    ap.add_argument("--embeddings", choices=["none", "cohere-v3"], default="none",
                    help="load the collection with precomputed vectors "
                         "(required by vsql_hybrid)")
    ap.add_argument("--mode", choices=["bm25", "text", "vector", "hybrid", "all"], default="all",
                    help="hybrid profiles: which search to run (default all "
                         "three; bm25 for vsql_hybrid, text for pgvector_hybrid)")
    ap.add_argument("--k", type=int, default=100,
                    help="results per query; ndcg uses the first 10, recall all k")
    ap.add_argument("--candidates", type=int, default=100,
                    help="hybrid: results taken from each search before fusion")
    ap.add_argument("--rank-by", choices=["distance", "score", "scan"],
                    default="distance",
                    help="hybrid: rank each list by its selected distance; by a "
                         "score-by-key function where the profile has one "
                         "(vsql_hybrid: bm25_score); or by the order the search "
                         "returned it (relies on the derived table keeping scan "
                         "order)")
    ap.add_argument("--rrf-k", type=int, default=60,
                    help="hybrid: the reciprocal rank fusion constant")
    ap.add_argument("--M", type=int, default=16, help="HNSW M (vsql_hybrid)")
    ap.add_argument("--ef-construction", type=int, default=64,
                    help="HNSW ef_construction (vsql_hybrid)")
    ap.add_argument("--ef-search", type=int, default=None,
                    help="SET vsql_vector.ef_search for the queries "
                         "(default: the server's). vsql_vector searches "
                         "max(LIMIT, ef_search) candidates, so a value below "
                         "the LIMIT changes nothing")
    ap.add_argument("--analyzer", default="english",
                    help="vsql_textsearch analyzer")
    ap.add_argument("--k1", type=float, default=0.9,
                    help="BM25 k1 (vsql_textsearch); 0.9 as the Anserini baselines")
    ap.add_argument("--b", type=float, default=0.4,
                    help="BM25 b (vsql_textsearch); 0.4 as the Anserini baselines")
    ap.add_argument("--index-mode", choices=["incremental", "post"], default=None,
                    help="index before the load or after it (default: the profile's)")
    ap.add_argument("--doc-bytes", type=int, default=DOC_MAX_BYTES,
                    help="cut every document to this many bytes of UTF-8, for "
                         f"every profile (default {DOC_MAX_BYTES}, the largest "
                         "DOC(n) vsql_textsearch accepts)")
    ap.add_argument("--insert-batch", type=int, default=200)
    ap.add_argument("--queries", type=int, default=0,
                    help="use only the first N queries (0 = all)")
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed passes over the queries before the timed one")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--query-only", action="store_true",
                    help="skip the load; query the table a previous run built")
    ap.add_argument("--socket", default=core.DEFAULT_SOCKET)
    ap.add_argument("--mysql", default=core.DEFAULT_MYSQL)
    args = ap.parse_args()

    prof = TEXT_PROFILES[args.profile]
    core.set_client(prof.get("client", "mysql"))
    index_mode = args.index_mode or prof["index_mode"]
    if index_mode != prof["index_mode"] and ("index_ddl" not in prof
                                             or prof.get("incremental_only")):
        print(f"ERROR: profile '{args.profile}' supports --index-mode "
              f"{prof['index_mode']} only.", file=sys.stderr)
        raise SystemExit(2)
    if prof.get("needs_embeddings") and args.embeddings == "none":
        print(f"ERROR: profile '{args.profile}' needs --embeddings cohere-v3.",
              file=sys.stderr)
        raise SystemExit(2)
    if args.ef_search is not None and "modes" not in prof:
        print("ERROR: --ef-search needs a hybrid profile.", file=sys.stderr)
        raise SystemExit(2)
    if args.rank_by == "score" and "hybrid_by_score" not in prof:
        print(f"ERROR: profile '{args.profile}' has no --rank-by score.",
              file=sys.stderr)
        raise SystemExit(2)
    if "modes" in prof:
        if args.mode != "all" and args.mode not in prof["modes"]:
            print(f"ERROR: profile '{args.profile}' has modes "
                  f"{', '.join(prof['modes'])}.", file=sys.stderr)
            raise SystemExit(2)
        modes = list(prof["modes"]) if args.mode == "all" else [args.mode]
        if "hybrid" in modes and args.candidates < args.k:
            print(f"WARNING: --candidates {args.candidates} is below --k {args.k}: "
                  f"hybrid returns at most {2 * args.candidates} results, and "
                  f"recall@{args.k} counts the missing ones.", file=sys.stderr)
    elif args.mode in ("all", "bm25"):
        modes = [None]
    else:
        print(f"ERROR: --mode {args.mode} needs a hybrid profile.", file=sys.stderr)
        raise SystemExit(2)

    doc_vecs = query_vecs = None
    if args.embeddings == "cohere-v3":
        docs, queries, qrels, doc_vecs, query_vecs = load_beir_cohere(args.dataset)
    else:
        docs, queries, qrels = load_beir(args.dataset)
    qids = list(queries)
    if args.queries > 0:
        qids = qids[:args.queries]
    # Document ids are strings in BEIR; the table keys them by position.
    doc_ids = [d for d, _ in docs]

    if args.doc_bytes < 1:
        print(f"ERROR: --doc-bytes must be at least 1, got {args.doc_bytes}.",
              file=sys.stderr)
        raise SystemExit(2)
    if prof.get("doc_column") and args.doc_bytes > DOC_MAX_BYTES:
        print(f"ERROR: vsql_textsearch holds at most {DOC_MAX_BYTES} bytes per "
              f"document; --doc-bytes {args.doc_bytes} is larger.", file=sys.stderr)
        raise SystemExit(2)
    bodies, cut = [], 0
    for _, text in docs:
        text, was_cut = cut_utf8(text, args.doc_bytes)
        cut += was_cut
        bodies.append(text)
    longest = max(len(t.encode("utf-8")) for t in bodies)
    dim = doc_vecs.shape[1] if doc_vecs is not None else 0

    print(f"profile={args.profile} dataset={args.dataset} docs={len(docs)} "
          f"queries={len(qids)} k={args.k} index_mode={index_mode} "
          f"embeddings={args.embeddings}" + (f" dim={dim}" if dim else ""))
    print(f"documents cut to {args.doc_bytes} bytes: {cut}")
    if prof.get("doc_column"):
        print(f"analyzer={args.analyzer} k1={args.k1} b={args.b}")
    if args.profile in ("pgvector_hybrid", "pg_fts"):
        print("text search: to_tsvector('english'), ranked by ts_rank")
    elif args.profile in ("pgtextsearch_hybrid", "pg_textsearch"):
        print(f"text search: pg_textsearch bm25, english, k1={args.k1} b={args.b}")
    if "modes" in prof:
        print(f"M={args.M} ef_construction={args.ef_construction} "
              f"candidates={args.candidates} rrf_k={args.rrf_k} "
              f"rank_by={args.rank_by}")
    core.report_config(args.mysql, args.socket, sum(len(t) for t in bodies))
    if prof["config_vars"]:
        names = ",".join(f"'{v}'" for v in prof["config_vars"])
        for line in core.run_sql(args.mysql, args.socket,
                                 f"SHOW GLOBAL VARIABLES WHERE Variable_name IN ({names});",
                                 want_rows=True):
            print("  " + line.replace("\t", " = "))

    pg = core.CLIENT == "psql"
    if pg:
        try:
            import psycopg
        except ImportError:
            raise SystemExit("profile '%s' needs psycopg "
                             "(pip install -r requirements.txt)" % args.profile)
        kind, host, port = core._parse_conn(args.socket)
        conninfo = (dict(host=host, port=port, user="bench", dbname="bench")
                    if kind == "tcp" else dict(host=host, dbname="bench"))
        DbError = psycopg.Error

        def connect():
            return psycopg.connect(**conninfo, autocommit=True,
                                   cursor_factory=psycopg.ClientCursor)

        def quote(v):
            # standard_conforming_strings is on; text cannot hold NUL.
            return "'" + v.replace("\x00", "").replace("'", "''") + "'"
    else:
        import pymysql
        DbError = pymysql.MySQLError

    if not args.query_only:
        tmpl = {
            "doc_bytes": max(1, longest),
            "dim": dim,
            "M": args.M,
            "efc": args.ef_construction,
            "k1": args.k1,
            "b": args.b,
            "options": ", ".join(
                f"{k} = {v.format(analyzer=args.analyzer, k1=args.k1, b=args.b)}"
                for k, v in prof.get("options", {}).items()),
        }
        index_ddl = prof.get("index_ddl")
        if index_ddl:
            index_ddl = index_ddl.format(**tmpl)
        if pg:
            lconn = connect()
            run = lconn.execute
            quote_v = quote
            run("DROP TABLE IF EXISTS t")
        else:
            core.run_sql(args.mysql, args.socket,
                         f"DROP DATABASE IF EXISTS {core.MYSQL_SCHEMA}; "
                         f"CREATE DATABASE {core.MYSQL_SCHEMA}; USE {core.MYSQL_SCHEMA};")
            core._mysql_conn(args.socket).select_db(core.MYSQL_SCHEMA)
            run = lambda sql: core.run_sql(args.mysql, args.socket, sql)
            quote_v = core._mysql_conn(args.socket).escape
        table_ddl = prof["table_ddl"].format(**tmpl)
        run(table_ddl + ";")
        if index_mode == "incremental" and index_ddl:
            run(index_ddl + ";")

        # Each statement is built just before it runs, so the whole load is
        # never held in memory; only the server's work is timed.
        cols = "(id, body, emb)" if dim else "(id, body)"

        def row(i):
            if dim:
                vec = quote_v(core.vec_lit(doc_vecs[i]))
                # SVECTOR takes text only through SVECTOR::FROM_STRING().
                if not pg:
                    vec = f"SVECTOR::FROM_STRING({vec})"
                return f"({i}, {quote_v(bodies[i])}, {vec})"
            return f"({i}, {quote_v(bodies[i])})"

        insert_s = 0.0
        for start in range(0, len(bodies), args.insert_batch):
            rows = ",".join(row(i) for i in
                            range(start, min(start + args.insert_batch, len(bodies))))
            stmt = f"INSERT INTO t {cols} VALUES {rows};"
            t0 = time.time()
            run(stmt)
            insert_s += time.time() - t0
        index_s = 0.0
        if index_mode == "post" and index_ddl:
            t0 = time.time()
            run(index_ddl + ";")
            index_s = time.time() - t0
        print(f"build_time_s={insert_s + index_s:.2f} "
              f"[insert={insert_s:.2f} index={index_s:.2f}]")
        if pg:
            # Statistics for the planner, as after any bulk load.
            t0 = time.time()
            run("ANALYZE t")
            print(f"analyze_s={time.time() - t0:.2f}")
    if args.build_only:
        return

    def scored(qid, ranked):
        return [d for d in ranked if d != qid][:args.k]

    def report(label, results, latencies=None, errors=None):
        ndcg = statistics.mean(ndcg_at(results[q], qrels[q], 10) for q in qids)
        recall = statistics.mean(recall_at(results[q], qrels[q], args.k) for q in qids)
        line = f"{label}ndcg@10={ndcg:.4f} recall@{args.k}={recall:.4f}"
        if latencies:
            lat = sorted(latencies)
            p = lambda f: lat[min(len(lat) - 1, int(f * len(lat)))] * 1000
            line += (f" qps={len(lat) / sum(lat):.1f} p50_ms={p(0.50):.2f} "
                     f"p99_ms={p(0.99):.2f}")
        print(line)
        if errors is not None:
            empty = sum(1 for q in qids if not results[q])
            print(f"queries with no results: {empty}, with errors: {len(errors)}")
            for qid, msg in list(errors.items())[:5]:
                print(f"  error on query {qid}: {msg}")

    # The reference for the vector and hybrid modes: exact cosine search over
    # the same vectors, ranked client-side.
    if doc_vecs is not None:
        import numpy as np
        with np.errstate(all="ignore"):
            doc_vecs /= np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        exact = {q: scored(q, [doc_ids[j] for j in
                               exact_cosine_top(doc_vecs, query_vecs[q], args.k + 1)])
                 for q in qids}
        report("exact cosine (client-side): ", exact)

    # One connection, the schema selected at connect; one parameterized query
    # per search (the client inlines the parameters, so each is a plain SQL
    # statement with literals).
    qconn = connect() if pg else core._new_mysql_conn(args.socket,
                                                      database=core.MYSQL_SCHEMA)
    cur = qconn.cursor()
    for stmt in prof.get("session_sql", []):
        cur.execute(stmt)
        print(f"session: {stmt}")
    ef_var = prof.get("ef_var")
    ef_search = None
    if ef_var:
        if pg:
            # pgvector defines hnsw.ef_search when its library loads.
            cur.execute("SELECT '[1]'::vector")
        if args.ef_search is not None:
            cur.execute(f"SET {'' if pg else 'SESSION '}{ef_var} = {int(args.ef_search)}")
        cur.execute(f"SHOW {ef_var}" if pg else f"SELECT @@SESSION.{ef_var}")
        ef_search = int(cur.fetchone()[0])
        print(f"{ef_var}={ef_search}")

    qlits = {q: core.vec_lit(query_vecs[q]) for q in qids} if query_vecs else {}

    for mode in modes:
        if mode is None:
            sql = prof["query_sql"]
            make = lambda qid: (queries[qid],) * prof["query_args"] + (args.k + 1,)
        else:
            sql, names = prof["modes"][mode]
            if mode == "hybrid" and args.rank_by != "distance":
                sql, names = prof[f"hybrid_by_{args.rank_by}"]
            # One more than k, so k remain when the query's own document is
            # dropped.
            def make(qid, names=names):
                vals = {"text": queries[qid], "vec": qlits.get(qid), "cand": args.candidates,
                        "rrf": args.rrf_k, "limit": args.k + 1}
                return tuple(vals[n] for n in names)
            # vsql_vector searches max(LIMIT, ef_search) candidates. pgvector
            # returns at most ef_search rows, so it is set to the same value.
            vec_limit = {"vector": args.k + 1, "hybrid": args.candidates}.get(mode)
            if vec_limit and prof.get("ef_is_cap"):
                cur.execute(f"SET {ef_var} = {max(vec_limit, ef_search)}")
            print(f"--- mode={mode}" + (
                f" (hnsw candidates searched: {max(vec_limit, ef_search)})"
                if vec_limit else ""))

        def search(qid):
            cur.execute(sql, make(qid))
            return [doc_ids[r[0]] for r in cur.fetchall()]

        # The plan of the first query, to show which index serves the search.
        if qids:
            cur.execute(("EXPLAIN " if pg else "EXPLAIN FORMAT=TREE ") + sql,
                        make(qids[0]))
            print("plan of the first query:")
            for r in cur.fetchall():
                for line in str(r[0]).splitlines():
                    # A query vector literal makes a plan line kilobytes long.
                    if len(line) > 200:
                        line = line[:200] + " ..."
                    print("  " + line)

        errors = {}
        for _ in range(args.warmup):
            for qid in qids:
                try:
                    search(qid)
                except DbError:
                    pass

        results, latencies = {}, []
        for qid in qids:
            t0 = time.perf_counter()
            try:
                ranked = search(qid)
            except DbError as e:
                errors[qid] = str(e)
                ranked = []
            latencies.append(time.perf_counter() - t0)
            results[qid] = scored(qid, ranked)

        report("" if mode is None else f"{mode}: ", results, latencies, errors)


if __name__ == "__main__":
    main()
