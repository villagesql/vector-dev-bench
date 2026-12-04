# vector-dev-bench

A lightweight, local (no Docker) harness for **iterating on in-database vector
(HNSW) indexes** — built for the fast rebuild-and-measure development loop, not
for heavyweight published comparisons.

> ⚠️ **vsql_vector requires in-development branches — it does NOT work on the
> `main` branch of villagesql-server or vsql-vector.** The custom vector index
> (`CREATE INDEX ... USING EXTENDED(hnsw)`) is not yet enabled on `main`, so you
> must build from the feature branches (see Prerequisites). The KNN scan routes
> under the classic optimizer (the server default), so no special compile flag is
> needed; `-DWITH_HYPERGRAPH_OPTIMIZER=ON` is only for exercising the hypergraph
> path via `OPTIMIZER=hypergraph`. MariaDB and pgvector work from their normal
> releases; this constraint is vsql-only.

It drives four engines and judges ANN quality by **recall** — the fraction of
the true k-nearest neighbours the index returns — because ANN indexes are
*approximate* and exact-match testing (MTR-style `.result` comparison) is
meaningless for them.

The suite is **three CLIs over a shared `harness_core.py`** (which owns the
profiles, connections, dataset loading, and the shared build path):

| CLI | what it measures |
|-----|------------------|
| `recall_bench.py` | recall@k + QPS + per-query latency across an ef_search sweep (the original; exits non-zero below a recall threshold, so it doubles as a gate). Also `--emit-queries` (dump the validated KNN SQL for a native driver) and `--dry-run` (transport floor). |
| `build_bench.py` | index build time + row-count; `--build-threads N` drives a **client-side parallel build** (N connections inserting into the same index concurrently). |
| `rw_bench.py` | **read-under-write**: N reader threads run KNN while M writer threads insert into the same index; reports per-second read QPS over time (read-alone → dip → recover), write rows/s, and read-latency p50/p95/p99 per phase. |
| `text_bench.py` | **full-text and hybrid search** on a BEIR collection: ranking quality (nDCG@10, recall@k against the relevance judgments), build time, and single-client QPS and p50/p99 latency. Profiles `vsql_textsearch` (bm25 index) and `mysql_fts` (built-in FULLTEXT) run on the same server; `vsql_hybrid` puts a bm25 and an HNSW index on one table and runs bm25, vector and hybrid (reciprocal rank fusion) searches, using Cohere's precomputed BEIR embeddings (`--embeddings cohere-v3`). `pgvector_hybrid` and `pgtextsearch_hybrid` run the same searches on PostgreSQL, with a pgvector HNSW index and either the built-in full-text search (`tsvector`, GIN, `ts_rank`) or a pg_textsearch bm25 index; `pg_fts` and `pg_textsearch` are their text-only profiles. `--rank-by distance\|score\|scan` picks how hybrid ranks each list. |

The three vector tools build the index first (via `harness_core.build_index`),
then do their own thing. They share the same `--profile`/`--metric`/`--dim`/
`--n`/`--M`/`--ef-construction`/`--dataset`/`--socket`/`--mysql` flags.
`text_bench.py` has its own build path and flags (`--help`).

## Supported engines (profiles)

| profile           | engine                    | client | vector input | index |
|-------------------|---------------------------|--------|--------------|-------|
| `vsql_vector`  | VillageSQL SVECTOR + HNSW | mysql  | text `'[...]'` | `CREATE INDEX ... USING EXTENDED(hnsw)` |
| `mariadb`         | MariaDB MHNSW             | mariadb| `Vec_FromText` | inline `VECTOR INDEX` |
| `pgvector`        | PostgreSQL + pgvector     | psql   | text `'[...]'` | `CREATE INDEX ... USING hnsw` |
| `google`          | Google MySQL 9.7 VECTOR + ScaNN | mysql | `string_to_vector('[...]')` | `CREATE VECTOR INDEX ... DISTANCE_MEASURE=...` |
| `turbovec`        | PostgreSQL + pg_turbovec, flat | psql | `'[...]'::turbovec.vector` | `CREATE INDEX ... USING turbovec ... WITH (lists = 0)` |
| `turbovec_ivf`    | PostgreSQL + pg_turbovec, IVF  | psql | `'[...]'::turbovec.vector` | `CREATE INDEX ... USING turbovec ... WITH (lists = N)` |
| `myvector`        | MySQL 8.4+ + MyVector component, HNSW | mysql | `myvector_construct('[...]')` | `MYVECTOR` column COMMENT + `CALL MYVECTOR_INDEX_BUILD` after the load |
| `vsql_cube`       | VillageSQL `cube` + R-tree (vsql-cube) | mysql | `'(x1,...,xd)'` | `CREATE INDEX ... USING EXTENDED(vsql_cube.rtree)` |
| `pg_cube`         | PostgreSQL `cube` + GiST  | psql   | `'(x1,...,xd)'::cube` | `CREATE INDEX ... USING gist` |
| `mysql_spatial`   | MySQL-family built-in SPATIAL index, 2D | mysql | `POINT(x, y)` | `CREATE SPATIAL INDEX` |
| `mysql_spatial_window` | the same, KNN within an index window | mysql | `POINT(x, y)` | `CREATE SPATIAL INDEX` |

The two cube profiles are exact KNN indexes, not ANN: recall must be 1.0 at
every setting, so the recall threshold is a correctness check, and there is
no `--ef-search`. They support the `l2`, `l1` and `linf` (Chebyshev) metrics,
and dimensions up to 100. Start VillageSQL with `EXTENSIONS=vsql_cube` (a
vsql-cube build with `-DVSQL_CUBE_RTREE=ON` staged in `veb_output_directory/`)
and PostgreSQL with `PG_EXTENSION=cube`. The R-tree cannot be built over
existing rows, so `vsql_cube` runs with `--index-mode incremental` only.
R-trees are meant for low dimensions; a `--dim` sweep (2, 4, 8, 16, 32) shows
where the index stops paying off.

The SPATIAL profiles run on any mysql-family server (VillageSQL, MySQL,
MariaDB) with no extension, on 2D points (`--dim 2`, `l2`). The SPATIAL index
serves window predicates rather than `ORDER BY ST_Distance(...) LIMIT k`, so
`mysql_spatial` runs the plain KNN query as the other engines do, and
`mysql_spatial_window` runs the common workaround: `MBRWithin(v,
ST_Buffer(q, r))` to read an index window, then order by distance. Its `r` is
`--ef-search / 1000`; the result is exact only if the window holds the `k`
nearest points, so sweep it (`--ef-search-sweep 50,100,200,400`) and read
recall and QPS together.

> **Client note (fairness).** The `client` column names the SQL *dialect*, not the
> transport. `vsql_vector`, `mariadb`, `google`, and `myvector` all speak the MySQL protocol and
> are driven by the **same PyMySQL code path** — identical connection setup, batching,
> and result handling; only the emitted SQL differs. So any client-side overhead is
> symmetric between them and cancels out in relative comparison. The Postgres
> profiles (`pgvector`, `turbovec*`) are the asymmetric client: they shell out to
> the `psql` CLI. (The `--mysql` flag is
> therefore vestigial for the query path — PyMySQL drives it regardless of which
> `mysql`/`mariadb` binary you point at; the flag still feeds the `start_*.sh`
> scripts and config reporting.)

## What this is NOT

This is the **development** harness. For a rigorous, external-facing comparison
(real ANN datasets like SIFT/GloVe with true ground truth, concurrency scaling,
p50/p99 latency, normalized-vs-tuned fairness passes, reproducible env manifests)
use a full framework such as ann-benchmarks or vector-bench. This harness trades
that rigour for a fast iteration loop:

- **Data is synthetic by default, real datasets optional.** With no `--dataset`,
  vectors are `numpy.random.standard_normal` and ground truth is computed exactly
  in numpy — a trustworthy *relative* signal for iterating that does not claim to
  reflect real-embedding recall. Pass `--dataset NAME` to run a standard
  ann-benchmarks dataset (e.g. `fashion-mnist-784-euclidean`) with its
  precomputed ground truth instead; that path uses real embeddings.
- **Real low-dimensional datasets** for the exact tree profiles (`vsql_cube`,
  `pg_cube`, the SPATIAL profiles) and the vector ones. `recall_bench` and
  `build_bench` hold out `--queries` rows (default 1000, seeded shuffle) as
  queries and load the rest (`--n` caps it); ground truth is computed in numpy.
  Each is downloaded once to `.datasets/`:

  | `--dataset` | rows | dim | what |
  |---|---|---|---|
  | `geonames-cities500` | 237,587 points | 2 | GeoNames places with population 500 or more, (longitude, latitude) in degrees (CC BY 4.0) |
  | `osm-buildings-sf` | 161,138 boxes | 2 | OpenStreetMap buildings in San Francisco, bounding boxes in degrees, from UCR-STAR's OSM2015/buildings (ODbL) |
  | `corel-colormoments` | 68,040 points | 9 | colour moments of Corel images (UCI Corel Image Features) |

  Distances are Euclidean on the coordinates as given (degrees for the
  geographic sets, not metres). Building rows are boxes, and the queries are
  the centres of held-out buildings; only `vsql_cube`, `pg_cube` and the SPATIAL
  profiles store boxes (as cube boxes or rectangular polygons), and the
  distance is from the query point to the box. For `mysql_spatial_window` the
  window radius `ef/1000` is in the data's units.
- **Client overhead is in the numbers.** QPS/latency go through a Python client
  (pymysql), so absolute latency includes client + round-trip overhead (~20µs
  transport floor — see `recall_bench.py --dry-run`). Use for *relative*
  comparisons. All three CLIs can drive real concurrency (multiprocessing, one
  connection per worker, no GIL): `recall_bench.py --readers N` fans queries
  across N reader processes for aggregate QPS, `build_bench --build-threads N`
  shards the build, and `rw_bench` runs readers against writers. Concurrency is
  for measuring contention/scaling, not absolute single-query latency (at
  `--readers 1` the query phase is serial per batch).
- **Build time** is real and the most trustworthy number.
- **read-under-write is a non-standard regime.** Mainstream ANN benchmarks
  (ann-benchmarks, VectorDBBench) are build-once-then-static-query. `rw_bench`
  fills the gap between those and YCSB/sysbench-style mixed-workload testing —
  see the read/write section below.

## Prerequisites

- Built server(s) for whichever engine(s) you want to run:
  - **vsql**: a VillageSQL server build + the `vsql_vector` extension built
    against it (staged into the server's `veb_output_directory/`). **Both must be
    the in-development custom-index feature branches, NOT `main`** (see the
    warning above):
    - the server, from a branch that carries the custom vector index and the
      read-under-write fix (a `row_not_found` skip in the KNN scan).
    - the `vsql_vector` extension, built `Release`/`-O3` against that server's
      SDK, from a branch that carries the full-ef-pool cursor for read-under-
      write backfill.
    (These are in-flight feature branches that carry the vector index until it
    lands on `main`. `rw_bench.py` in particular NEEDS both fixes — without them
    concurrent KNN-read + INSERT fails with error 122.)
  - **mariadb**: a MariaDB 11.7+ build tree *or* an installed package (e.g.
    Homebrew `mariadb@11.8`). Both layouts are auto-detected.
  - **pgvector**: PostgreSQL 15+ with the `vector` extension available.
  - **turbovec**: PostgreSQL 13-18 with [pg_turbovec](https://github.com/gburd/pg_turbovec)
    installed into it (a Rust/pgrx build: `cargo pgrx install --release
    --pg-config $PGBIN/pg_config`). The index needs dim to be a multiple of 8.
  - **google**: a MySQL 9.7.1 build of Google's vector search proposal
    ([mysql-server commit 51e4510](https://github.com/mysql/mysql-server/commit/51e4510c44b1e039321ff6e91ab56d62a0d50aac),
    shared on [mysql-community#3](https://github.com/mysql/mysql-community/issues/3)),
    plus the ScaNN runtime `libscann.so` built with its
    `kmeans_interface/build_scann.sh`. Its authors describe it as an
    experimental proof of concept.
  - **myvector**: Docker, plus a [MyVector](https://github.com/askdba/myvector)
    component build (`libmyvector_component.so` + `myvector.json`) and its
    install SQL (`sql/myvector_install_component.sql`). It runs in a stock
    `mysql:<tag>` image (8.4 by default); no server build is needed.
- Python venv with numpy (and h5py for real `--dataset` runs):
  ```
  python3 -m venv .venv && . .venv/bin/activate && pip install numpy h5py
  ```
  (mariadb runs also want the `mariadb` Python connector if you extend past the
  CLI path; the current harness shells out to the CLI clients.)

## Usage

Each engine has a `start_*.sh` that boots a throwaway scratch cluster (fresh
datadir, unix socket, gates baked in) and prints its socket. Point it at your
build via env vars, then run the CLI you want against that socket.

### recall + QPS (recall_bench.py)
```bash
SRV_BUILD=/path/to/villagesql/build \
EXTENSIONS=vsql_vector \
  bash start_server.sh                       # boots on .run/mysqld.sock

python recall_bench.py --profile vsql_vector --metric l2 --dim 32 \
  --n 20000 --M 8 --ef-construction 100 --ef-search-sweep 50,100,200,400 \
  --mysql /path/to/villagesql/build/runtime_output_directory/mysql
```

MariaDB / pgvector are the same, with their profile + start script:
```bash
MB=/opt/homebrew/opt/mariadb@11.8 bash start_mariadb.sh
python recall_bench.py --profile mariadb --metric l2 --dim 32 --n 20000 \
  --M 8 --ef-search-sweep 100,200,400 \
  --mysql /opt/homebrew/opt/mariadb@11.8/bin/mariadb --socket .run-maria/mariadb.sock

SHARED_BUFFERS=4GB MAINT_WORK_MEM=2GB bash start_postgres.sh
python recall_bench.py --profile pgvector --metric l2 --dim 32 --n 20000 \
  --M 8 --ef-construction 100 --ef-search-sweep 100,200,400 \
  --mysql /opt/homebrew/opt/postgresql@17/bin/psql --socket .run-pg
```

Google MySQL + ScaNN boots with `start_gv.sh`. ScaNN is a trained index, so it
is built after the data loads (`--index-mode post`, at least 1000 rows), and
`--ef-search-sweep` sweeps `num_leaves_to_search`. ScaNN quantizes vectors, so
recall plateaus below 1.0. RUNBOOK.md has the full steps.
```bash
GV_BUILD=/path/to/google-mysql/build SCANN_LIB=/path/to/dir/with/libscann.so \
  bash start_gv.sh                           # boots on .run-gv/mysqld.sock
python recall_bench.py --profile google --dataset fashion-mnist-784-euclidean \
  --queries 1000 -k 10 --index-mode post --ef-search-sweep 10,50,100,200 \
  --mysql $GV_BUILD/bin/mysql --socket .run-gv/mysqld.sock
```

pg_turbovec boots with the same `start_postgres.sh`, with `PG_EXTENSION=pg_turbovec`,
which also preloads the library (without that its `turbovec.*` settings don't
exist and every `SET` is silently ignored; the script fails if they are missing).
It is not a graph index: it scans 4-bit TurboQuant codes for candidates and
reranks them against the full-precision vectors, so `--M`/`--ef-construction`
don't apply. `--ef-search-sweep` sweeps `turbovec.search_k` (the candidate
budget) for `turbovec`, and `turbovec.probes` (IVF cells scanned) for
`turbovec_ivf`. Both pin `turbovec.scan_parallelism = 1`, one thread per query
like the other engines. `turbovec_ivf` trains its cells at `CREATE INDEX`, so it
needs `--index-mode post`; `--lists N` sets the cell count (default
`round(sqrt(n))`).
```bash
PG_EXTENSION=pg_turbovec SHARED_BUFFERS=4GB MAINT_WORK_MEM=2GB bash start_postgres.sh
python recall_bench.py --profile turbovec --dataset fashion-mnist-784-euclidean \
  --queries 1000 -k 10 --index-mode post --ef-search-sweep 10,20,40,80,160 \
  --mysql /opt/homebrew/opt/postgresql@17/bin/psql --socket .run-pg
python recall_bench.py --profile turbovec_ivf --dataset fashion-mnist-784-euclidean \
  --queries 1000 -k 10 --index-mode post --ef-search-sweep 4,8,16,32 \
  --mysql /opt/homebrew/opt/postgresql@17/bin/psql --socket .run-pg
```

MyVector boots with `start_myvector.sh`: a stock `mysql:<tag>` container with the
component installed, its UDFs and procedures registered, and the `myvector.cnf` it
needs to connect back to the server. It prints the `tcp:` spec to pass as
`--socket`. The vector lives in a `VARBINARY` column whose `MYVECTOR` COMMENT
declares the HNSW index. The graph is built by a stored procedure after the load,
so the profile needs `--index-mode post`. KNN uses MyVector's `myvector_ann_set`
form (the `MYVECTOR_IS_ANN` syntax is rewritten by a parse hook that rejects
multi-statement batches) and takes `ef_search` inline, so pass `--ef-search` or
`--ef-search-sweep`. Metrics: l2 and cosine. The index is created with
`online=Y`, so a MyVector background thread follows the binlog and applies
`rw_bench.py`'s concurrent writes to the graph asynchronously, after commit;
the other engines update the index inside the INSERT, so writer throughput here
excludes index maintenance. Its capacity is fixed at build time, so
`rw_bench.py` reserves room for those writes and caps them (`--rw-max-rows`,
default 100,000). Unused capacity is cheap: at 784 dims, a 102,000-row index
grew mysqld's RSS by ~10 MB at build vs ~8 MB for 2,000; memory is only touched
as rows are added.
```bash
MYVECTOR_SO=/path/to/libmyvector_component.so \
MYVECTOR_PROCS=/path/to/myvector/sql/myvector_install_component.sql \
  bash start_myvector.sh                     # prints tcp:127.0.0.1:3308
python recall_bench.py --profile myvector --dataset fashion-mnist-784-euclidean \
  --queries 1000 -k 10 --index-mode post --ef-search-sweep 10,20,50,100,200 \
  --socket tcp:127.0.0.1:3308
```

### parallel build (build_bench.py)
Client-driven parallel index build — N connections insert into the same index
concurrently. (Server-internal parallel-DDL `innodb_parallel_read_threads`
DEGRADES; client-side sharding is the working path, ~3x at 4 threads.)
```bash
python build_bench.py --profile vsql_vector --dataset fashion-mnist-784-euclidean \
  --M 16 --ef-construction 200 --build-threads 4 \
  --mysql .../mysql --socket .run/mysqld.sock
# reports build_time_s + rows=N/N committed
# --no-index isolates plain-column insert cost from graph-build cost.
```

### read-under-write (rw_bench.py)
N readers run KNN while M writers insert random vectors into the SAME index for a
window in the middle. Reports per-second read QPS (read-alone → dip → recover), a
sparkline, write rows/s, and read-latency p50/p95/p99 per phase.
```bash
python rw_bench.py --profile vsql_vector --metric l2 --dim 32 --n 20000 \
  --M 16 --ef-construction 200 --ef-search 100 \
  --readers 4 --rw-duration 12 \
  --rw-write-threads 4 --rw-write-start 4 --rw-write-duration 4 --rw-write-delay 0 \
  --mysql .../mysql --socket .run/mysqld.sock
```
Note: this exercises a real MVCC read-under-write path — see the server fix that
made concurrent KNN-read + INSERT work at REPEATABLE READ (full-ef-pool cursor +
skip-on-not-found). `--rw-read-uncommitted` is a diagnostic (READ UNCOMMITTED
reader); `--rw-read-sql "SELECT MAX(id) FROM t"` is a plain-read control.

The writers can also delete and update. `--rw-write-mix` sets the weights of
the operations; writer w owns the ids with id % writers == w and deletes or
updates only those, so writers never conflict with each other:
```bash
python rw_bench.py --profile vsql_vector --metric l2 --dim 32 --n 20000 \
  --readers 4 --rw-duration 30 --rw-write-threads 4 --rw-write-start 5 \
  --rw-write-duration 20 --rw-write-mix insert=40,delete=30,update_vec=30 \
  --rw-txn-ops 4 --mysql .../mysql --socket .run/mysqld.sock
```
It then also reports each operation's rate, failed transactions by error code,
and the table's row count before and after.

Every run also counts short results: KNN queries with LIMIT k that returned
fewer than k rows, per phase, with how many rows they returned.

## Key flags

Shared (all three CLIs):
- `--profile`  vsql_vector | mariadb | pgvector | turbovec | turbovec_ivf | google |
  myvector | varchar_ctrl (a plain-VARCHAR
  control — no vector engine, insert-only; use to prove a failure is server-side
  vs harness)
- `--metric`   l2 | cosine | l1 | ip   (must be supported by the profile; `google`
  takes l2, cosine, and ip; `myvector` takes l2 and cosine)
- `--dim --n -k`   dataset shape;  `--dataset NAME`  real ann-benchmarks dataset
  (precomputed ground truth; sets dim + metric) or real low-dimensional dataset
  (sets dim; see above)
- `--M --ef-construction`    HNSW build params (MariaDB ignores ef_construction —
  hardcoded to 10 upstream)
- `--lists N`    IVF cell count for `turbovec_ivf` (default `round(sqrt(n))`;
  recall_bench and build_bench)
- `--no-index`   build the column with no index (build-floor / insert-cost probe)
- `--insert-batch N`   rows per INSERT statement (default 1000)
- `--mysql --socket` / `--host --port`   client + connection

recall_bench.py:
- `--queries N` / `-k` / `--ef-search N` / `--ef-search-sweep a,b,c` (build once,
  re-query at each ef — the recall/QPS Pareto) / `--threshold` (recall gate,
  default 0.95) / `--emit-queries FILE` / `--dry-run` / `--build-only`

build_bench.py:
- `--build-threads N`   client-side parallel build (N concurrent inserters)

rw_bench.py:
- `--readers N` / `--rw-duration S` / `--rw-write-threads M` / `--rw-write-start S`
  / `--rw-write-duration S` / `--rw-write-delay S` (0 = busy-write; dials write
  pressure) / `--rw-write-batch N` / `--rw-max-rows N` (cap on total rows written;
  unbounded except for fixed-capacity indexes like `myvector`, which default to
  100,000 and reserve that headroom) / `--rw-csv FILE` / `--rw-read-uncommitted`
  (diagnostic) / `--rw-read-sql SQL` (control)
- `--rw-write-mix insert=W,delete=W,update_vec=W` (default `insert=100`, the
  insert-only load) / `--rw-txn-ops N` (operations per transaction in a mixed
  load) / `--rw-update-mode move|random` (update_vec moves the vector by small
  noise, or replaces it) / `--rw-move-sigma F` (move noise as a fraction of the
  per-dimension std, default 0.1). Not available for `myvector`.

## Methodology notes (learned the hard way)

- **Compile with optimization.** Verify the engine *and any extension* are built
  `-O2`/`-O3`, not `-O0`. An unoptimized extension build understated results by
  ~6-10x here; the SIMD-vs-scalar codegen difference is enormous for the distance
  kernel.
- **Prevent machine sleep** on long unattended runs: wrap them in
  `caffeinate -dimsu` (macOS). An idle/locked machine throttled one overnight run
  ~13x, silently.
- **Run one engine at a time** for build/scan timing at scale — concurrent
  servers with large buffer pools contend and skew wall-clock.
- **Match config** across engines (buffer pool, durability) and note asymmetries
  you cannot match (e.g. MariaDB's fixed ef_construction=10, pgvector's native
  path being bulk `CREATE INDEX` rather than incremental).
- **Guard against silent full-scan.** Recall pinned at exactly 1.0 that does not
  fall with lower ef_search usually means the index is not being used (the
  optimizer chose a brute-force scan). `EXPLAIN` to confirm the index is in plan.
  The flat `turbovec` profile is the exception to reading flat recall as a
  fallback: it scans every code by design, and its recall levels off once
  `search_k` is a little above k. `EXPLAIN` is still how to confirm it.
