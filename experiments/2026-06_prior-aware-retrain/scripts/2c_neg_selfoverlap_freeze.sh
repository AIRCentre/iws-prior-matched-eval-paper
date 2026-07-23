#!/usr/bin/env bash
# 2c stage 1c (re-run) -- transaction-wrapped so the temp tables and the \copy
# export sit on one backend (the earlier bare \copy lost the temp table between
# autocommit statements, most likely a transaction-pooling layer rotating
# backends; a single BEGIN..COMMIT pins one backend and is safe regardless of the
# true cause). Adds the sub-day-threshold sensitivity (0.5 / 1 / 2 d) to show the
# 1-day glue cut is not load-bearing, and exports the <1 d sub-day edge artefact.
# Read-only DB (TEMP only). No GPU.
set -euo pipefail

MANIFEST=/tmp/dataset_manifest_20260621T120557Z.csv
COLO=/tmp/2c_neg_colocated_ids.csv
SUBDAY=/tmp/2c_neg_subday_edges.csv

test -f "$MANIFEST" || { echo "manifest missing: $MANIFEST" >&2; exit 1; }
test -f "$COLO"     || { echo "colocated-id list missing: $COLO" >&2; exit 1; }

. "$HOME/.config/secrets.env"
: "${PG_IWS_PASSWORD:?PG_IWS_PASSWORD not set}"
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c timezone=UTC -c statement_timeout=180000'

psql -h "${PGHOST:?set PGHOST}" -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1 -q <<SQL
\timing on
BEGIN;

CREATE TEMP TABLE man(
  serial_id bigint, esa_id text, label int, n_experts int,
  start_time_utc timestamptz, orbit bigint,
  centre_lon double precision, centre_lat double precision, lon_bbox_wrap boolean);
\copy man FROM '$MANIFEST' WITH (FORMAT csv, HEADER true)

CREATE TEMP TABLE colo(neg_id bigint);
\copy colo FROM '$COLO' WITH (FORMAT csv, HEADER true)

CREATE TEMP TABLE neg_geom AS
SELECT m.serial_id, md.geom, m.start_time_utc, (c.neg_id IS NOT NULL) AS is_colo
FROM man m
JOIN metadata md ON md.serial_id = m.serial_id
LEFT JOIN colo c ON c.neg_id = m.serial_id
WHERE m.label = 0;
CREATE INDEX neg_geom_gix ON neg_geom USING gist(geom);
ANALYZE neg_geom;

CREATE TEMP TABLE neg_pairs AS
SELECT a.serial_id AS aid, b.serial_id AS bid,
       abs(extract(epoch FROM (a.start_time_utc - b.start_time_utc))) / 86400.0 AS gap_days,
       a.is_colo AS a_colo, b.is_colo AS b_colo
FROM neg_geom a JOIN neg_geom b
  ON a.serial_id < b.serial_id AND a.geom && b.geom
WHERE ST_Intersects(a.geom, b.geom) AND NOT ST_Touches(a.geom, b.geom);

\echo == sub-day glue sensitivity: pairs at gap < 0.5 / 1 / 2 days ==
SELECT count(*) FILTER (WHERE gap_days < 0.5) AS pairs_lt_0_5d,
       count(*) FILTER (WHERE gap_days < 1.0) AS pairs_lt_1d,
       count(*) FILTER (WHERE gap_days < 2.0) AS pairs_lt_2d
FROM neg_pairs;

\echo == distinct negatives glued at gap < 0.5 / 1 / 2 days ==
SELECT
  (SELECT count(*) FROM (SELECT aid AS n FROM neg_pairs WHERE gap_days<0.5 UNION SELECT bid FROM neg_pairs WHERE gap_days<0.5) u) AS negs_lt_0_5d,
  (SELECT count(*) FROM (SELECT aid AS n FROM neg_pairs WHERE gap_days<1.0 UNION SELECT bid FROM neg_pairs WHERE gap_days<1.0) u) AS negs_lt_1d,
  (SELECT count(*) FROM (SELECT aid AS n FROM neg_pairs WHERE gap_days<2.0 UNION SELECT bid FROM neg_pairs WHERE gap_days<2.0) u) AS negs_lt_2d;

\echo == <1d glue: off-hotspot vs co-located ==
SELECT count(*) AS subday_pairs,
       count(*) FILTER (WHERE NOT a_colo AND NOT b_colo) AS both_offhotspot,
       count(*) FILTER (WHERE a_colo OR b_colo) AS involves_colocated
FROM neg_pairs WHERE gap_days < 1;

\echo == <1d glue: max degree (chaining proxy) ==
WITH sd AS (SELECT aid, bid FROM neg_pairs WHERE gap_days < 1),
     deg AS (SELECT nid, count(*) AS d FROM (SELECT aid AS nid FROM sd UNION ALL SELECT bid FROM sd) u GROUP BY nid)
SELECT max(d) AS max_degree FROM deg;

\copy (SELECT aid, bid, gap_days FROM neg_pairs WHERE gap_days < 1 ORDER BY aid, bid) TO '$SUBDAY' WITH (FORMAT csv, HEADER true)

COMMIT;
SQL
echo "sub-day edges -> $SUBDAY ($(($(wc -l < "$SUBDAY") - 1)) rows)"
echo "== 2c stage 1c re-run done =="
