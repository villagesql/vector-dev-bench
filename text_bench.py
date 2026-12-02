#!/usr/bin/env python3
# Copyright (c) 2026 VillageSQL Contributors
# SPDX-License-Identifier: Apache-2.0
"""
text_bench.py: full-text search, ranking quality against relevance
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

Profiles (TEXT_PROFILES) declare each engine's SQL surface:

  vsql_textsearch  VillageSQL DOC column + vsql_textsearch bm25 index (start
                   the server with EXTENSIONS=vsql_textsearch). The index must
                   exist before the rows (incremental only).
  mysql_fts        the built-in InnoDB FULLTEXT index, natural language mode,
                   ordered by relevance. Built after the load by default.

The engines analyze text differently (stemming, stop words, minimum token
length), and their ranking functions differ; the run reports the settings that
decide them.
"""
import argparse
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

# The longest DOC(n) vsql_textsearch accepts, in bytes.
DOC_MAX_BYTES = 12000

TEXT_PROFILES = {
    "vsql_textsearch": {
        "extension": "vsql_textsearch",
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
    ap.add_argument("--k", type=int, default=100,
                    help="results per query; ndcg uses the first 10, recall all k")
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
    if index_mode != prof["index_mode"] and "index_ddl" not in prof:
        print(f"ERROR: profile '{args.profile}' supports --index-mode "
              f"{prof['index_mode']} only.", file=sys.stderr)
        raise SystemExit(2)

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
    if args.profile == "vsql_textsearch" and args.doc_bytes > DOC_MAX_BYTES:
        print(f"ERROR: vsql_textsearch holds at most {DOC_MAX_BYTES} bytes per "
              f"document; --doc-bytes {args.doc_bytes} is larger.", file=sys.stderr)
        raise SystemExit(2)
    bodies, cut = [], 0
    for _, text in docs:
        text, was_cut = cut_utf8(text, args.doc_bytes)
        cut += was_cut
        bodies.append(text)
    longest = max(len(t.encode("utf-8")) for t in bodies)

    print(f"profile={args.profile} dataset={args.dataset} docs={len(docs)} "
          f"queries={len(qids)} k={args.k} index_mode={index_mode}")
    print(f"documents cut to {args.doc_bytes} bytes: {cut}")
    if args.profile == "vsql_textsearch":
        print(f"analyzer={args.analyzer} k1={args.k1} b={args.b}")
    core.report_config(args.mysql, args.socket, sum(len(t) for t in bodies))
    if prof["config_vars"]:
        names = ",".join(f"'{v}'" for v in prof["config_vars"])
        for line in core.run_sql(args.mysql, args.socket,
                                 f"SHOW GLOBAL VARIABLES WHERE Variable_name IN ({names});",
                                 want_rows=True):
            print("  " + line.replace("\t", " = "))

    import pymysql

    if not args.query_only:
        tmpl = {
            "doc_bytes": max(1, longest),
            "options": ", ".join(
                f"{k} = {v.format(analyzer=args.analyzer, k1=args.k1, b=args.b)}"
                for k, v in prof.get("options", {}).items()),
        }
        index_ddl = prof.get("index_ddl")
        core.run_sql(args.mysql, args.socket,
                     f"DROP DATABASE IF EXISTS {core.MYSQL_SCHEMA}; "
                     f"CREATE DATABASE {core.MYSQL_SCHEMA}; USE {core.MYSQL_SCHEMA};")
        core._mysql_conn(args.socket).select_db(core.MYSQL_SCHEMA)
        table_ddl = prof["table_ddl"].format(**tmpl)
        core.run_sql(args.mysql, args.socket, table_ddl + ";")
        if index_mode == "incremental" and index_ddl:
            core.run_sql(args.mysql, args.socket, index_ddl + ";")

        # Statements are built before the timed region; only the server's work
        # is timed.
        conn = core._mysql_conn(args.socket)
        stmts = []
        for start in range(0, len(bodies), args.insert_batch):
            rows = ",".join(
                f"({i}, {conn.escape(bodies[i])})"
                for i in range(start, min(start + args.insert_batch, len(bodies))))
            stmts.append(f"INSERT INTO t VALUES {rows};")
        t0 = time.time()
        for s in stmts:
            core.run_sql(args.mysql, args.socket, s)
        insert_s = time.time() - t0
        index_s = 0.0
        if index_mode == "post" and index_ddl:
            t0 = time.time()
            core.run_sql(args.mysql, args.socket, index_ddl + ";")
            index_s = time.time() - t0
        print(f"build_time_s={insert_s + index_s:.2f} "
              f"[insert={insert_s:.2f} index={index_s:.2f}]")
    if args.build_only:
        return

    # One connection, the schema selected at connect; one parameterized query
    # per search (the client inlines the parameters, so each is a plain SQL
    # statement with literals).
    qconn = core._new_mysql_conn(args.socket, database=core.MYSQL_SCHEMA)
    cur = qconn.cursor()

    # One more than k, so k remain when the query's own document is dropped.
    def search(text):
        params = (text,) * prof["query_args"] + (args.k + 1,)
        cur.execute(prof["query_sql"], params)
        return [doc_ids[r[0]] for r in cur.fetchall()]

    def scored(qid, ranked):
        return [d for d in ranked if d != qid][:args.k]

    # The plan of the first query, to show which index serves the search.
    if qids:
        params = (queries[qids[0]],) * prof["query_args"] + (args.k + 1,)
        cur.execute("EXPLAIN FORMAT=TREE " + prof["query_sql"], params)
        print("plan of the first query:")
        for row in cur.fetchall():
            for line in str(row[0]).splitlines():
                print("  " + line)

    errors = {}
    for _ in range(args.warmup):
        for qid in qids:
            try:
                search(queries[qid])
            except pymysql.MySQLError:
                pass

    results, latencies = {}, []
    for qid in qids:
        t0 = time.perf_counter()
        try:
            ranked = search(queries[qid])
        except pymysql.MySQLError as e:
            errors[qid] = str(e)
            ranked = []
        latencies.append(time.perf_counter() - t0)
        results[qid] = scored(qid, ranked)

    ndcg = statistics.mean(ndcg_at(results[q], qrels[q], 10) for q in qids)
    recall = statistics.mean(recall_at(results[q], qrels[q], args.k) for q in qids)
    lat = sorted(latencies)
    p = lambda f: lat[min(len(lat) - 1, int(f * len(lat)))] * 1000
    print(f"ndcg@10={ndcg:.4f} recall@{args.k}={recall:.4f} "
          f"qps={len(lat) / sum(lat):.1f} p50_ms={p(0.50):.2f} p99_ms={p(0.99):.2f}")
    empty = sum(1 for q in qids if not results[q])
    print(f"queries with no results: {empty}, with errors: {len(errors)}")
    for qid, msg in list(errors.items())[:5]:
        print(f"  error on query {qid}: {msg}")


if __name__ == "__main__":
    main()
