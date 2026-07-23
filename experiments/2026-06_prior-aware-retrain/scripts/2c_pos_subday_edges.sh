#!/usr/bin/env bash
# 2c step 1 -- export the POSITIVE sub-day glue edges (the last split input).
# Same instrument as the negative self-overlap: true footprint interior overlap
# (ST_Intersects AND NOT ST_Touches) among the positives, with the start_time gap,
# keeping the sub-day (< 1 d) pairs -- the genuine pixel near-duplicates that must
# not straddle the split (D21). Reports the gap sensitivity (0.5/1/2 d) and degree,
# exports the < 1 d edges. Transaction-wrapped (single backend). Read-only, TEMP.
set -euo pipefail

MANIFEST=/tmp/dataset_manifest_20260621T120557Z.csv
PSUBDAY=/tmp/2c_pos_subday_edges.csv
test -f "$MANIFEST" || { echo "manifest missing: $MANIFEST" >&2; exit 1; }

. "$HOME/.config/secrets.env"
: "${PG_IWS_PASSWORD:?PG_IWS_PASSWORD not set}"
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c timezone=UTC -c statement_timeout=120000'

psql -h "${PGHOST:?set PGHOST}" -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1 -q <<SQL
\timing on
BEGIN;

CREATE TEMP TABLE man(
  serial_id bigint, esa_id text, label int, n_experts int,
  start_time_utc timestamptz, orbit bigint,
  centre_lon double precision, centre_lat double precision, lon_bbox_wrap boolean);
\copy man FROM '$MANIFEST' WITH (FORMAT csv, HEADER true)

CREATE TEMP TABLE pos_geom AS
SELECT m.serial_id, md.geom, m.start_time_utc
FROM man m JOIN metadata md ON md.serial_id = m.serial_id
WHERE m.label = 1;
CREATE INDEX pos_geom_gix ON pos_geom USING gist(geom);
ANALYZE pos_geom;

\echo == pos_geom rows (expect 6868) ==
SELECT count(*) AS pos_rows FROM pos_geom;

CREATE TEMP TABLE pos_pairs AS
SELECT a.serial_id AS aid, b.serial_id AS bid,
       abs(extract(epoch FROM (a.start_time_utc - b.start_time_utc))) / 86400.0 AS gap_days
FROM pos_geom a JOIN pos_geom b
  ON a.serial_id < b.serial_id AND a.geom && b.geom
WHERE ST_Intersects(a.geom, b.geom) AND NOT ST_Touches(a.geom, b.geom);

\echo == true overlap pairs among positives (= D20 hotspot edges) ==
SELECT count(*) AS true_overlap_pairs FROM pos_pairs;

\echo == sub-day glue sensitivity: pairs at gap < 0.5 / 1 / 2 days ==
SELECT count(*) FILTER (WHERE gap_days < 0.5) AS pairs_lt_0_5d,
       count(*) FILTER (WHERE gap_days < 1.0) AS pairs_lt_1d,
       count(*) FILTER (WHERE gap_days < 2.0) AS pairs_lt_2d
FROM pos_pairs;

\echo == <1d glue: distinct positives and max degree (chaining proxy) ==
WITH sd AS (SELECT aid, bid FROM pos_pairs WHERE gap_days < 1),
     deg AS (SELECT nid, count(*) AS d
             FROM (SELECT aid AS nid FROM sd UNION ALL SELECT bid FROM sd) u
             GROUP BY nid)
SELECT count(*) AS distinct_pos_in_subday,
       percentile_disc(0.50) WITHIN GROUP (ORDER BY d) AS median_degree,
       max(d) AS max_degree
FROM deg;

\copy (SELECT aid, bid, gap_days FROM pos_pairs WHERE gap_days < 1 ORDER BY aid, bid) TO '$PSUBDAY' WITH (FORMAT csv, HEADER true)

COMMIT;
SQL
echo "positive sub-day edges -> $PSUBDAY ($(($(wc -l < "$PSUBDAY") - 1)) rows)"
echo "== 2c step 1 done =="
