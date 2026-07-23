#!/usr/bin/env bash
# 2c stage 1a -- negative/positive-hotspot co-location.
# How many of the 126,742 manifest negatives interior-overlap a positive hotspot
# footprint (same predicate D20 built the hotspots with: ST_Intersects AND NOT
# ST_Touches, on the true metadata.geom). This is the extrapolation-bookkeeping
# population -- negatives that must travel with a held-out positive hotspot.
# Read-only: TEMP tables + one CSV to /tmp. No DB writes, no GPU.
set -euo pipefail

MANIFEST=/tmp/dataset_manifest_20260621T120557Z.csv
HOTSPOT=/config/repos/iws-classifier-lab/experiments/2026-06_prior-aware-retrain/results/positives_hotspot_id_20260621T120557Z.csv

test -f "$MANIFEST" || { echo "manifest missing: $MANIFEST" >&2; exit 1; }
test -f "$HOTSPOT"  || { echo "hotspot csv missing: $HOTSPOT" >&2; exit 1; }

. "$HOME/.config/secrets.env"
: "${PG_IWS_PASSWORD:?PG_IWS_PASSWORD not set}"
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c timezone=UTC -c statement_timeout=120000'

psql -h "${PGHOST:?set PGHOST}" -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1 -q <<SQL
\timing on

CREATE TEMP TABLE man(
  serial_id bigint, esa_id text, label int, n_experts int,
  start_time_utc timestamptz, orbit bigint,
  centre_lon double precision, centre_lat double precision, lon_bbox_wrap boolean);
\copy man FROM '$MANIFEST' WITH (FORMAT csv, HEADER true)

CREATE TEMP TABLE pos(
  serial_id bigint, hotspot_id int, start_time_utc timestamptz,
  centre_lon double precision, centre_lat double precision);
\copy pos FROM '$HOTSPOT' WITH (FORMAT csv, HEADER true)

\echo == manifest / hotspot sanity ==
SELECT 'man_total' AS k, count(*) AS v FROM man
UNION ALL SELECT 'man_neg', count(*) FROM man WHERE label=0
UNION ALL SELECT 'man_pos', count(*) FROM man WHERE label=1
UNION ALL SELECT 'pos_rows', count(*) FROM pos
UNION ALL SELECT 'pos_hotspots', count(DISTINCT hotspot_id) FROM pos;

CREATE TEMP TABLE neg_geom AS
SELECT m.serial_id, md.geom
FROM man m JOIN metadata md ON md.serial_id = m.serial_id
WHERE m.label = 0;
CREATE INDEX neg_geom_gix ON neg_geom USING gist(geom);

CREATE TEMP TABLE pos_geom AS
SELECT p.serial_id, p.hotspot_id, md.geom
FROM pos p JOIN metadata md ON md.serial_id = p.serial_id;
CREATE INDEX pos_geom_gix ON pos_geom USING gist(geom);

\echo == geom resolution (must equal man_neg and pos_rows above) ==
SELECT 'neg_geom_rows' AS k, count(*) AS v FROM neg_geom
UNION ALL SELECT 'pos_geom_rows', count(*) FROM pos_geom;

ANALYZE neg_geom;
ANALYZE pos_geom;

CREATE TEMP TABLE attach AS
SELECT DISTINCT n.serial_id AS neg_id, pg.hotspot_id
FROM neg_geom n
JOIN pos_geom pg
  ON ST_Intersects(n.geom, pg.geom) AND NOT ST_Touches(n.geom, pg.geom);

\echo == co-location headline ==
SELECT 'neg_total' AS k, (SELECT count(*) FROM neg_geom) AS v
UNION ALL SELECT 'neg_colocated', count(DISTINCT neg_id) FROM attach
UNION ALL SELECT 'hotspots_with_neg', count(DISTINCT hotspot_id) FROM attach
UNION ALL SELECT 'neg_bridging_gt1_hotspot',
  (SELECT count(*) FROM (SELECT neg_id FROM attach GROUP BY neg_id HAVING count(DISTINCT hotspot_id) > 1) t);

\echo == attached negatives per hotspot (over hotspots that gained >=1) ==
WITH per AS (SELECT hotspot_id, count(DISTINCT neg_id) AS n_neg FROM attach GROUP BY hotspot_id)
SELECT count(*) AS hotspots_with_neg,
       min(n_neg) AS min,
       percentile_disc(0.5)  WITHIN GROUP (ORDER BY n_neg) AS p50,
       percentile_disc(0.9)  WITHIN GROUP (ORDER BY n_neg) AS p90,
       percentile_disc(0.99) WITHIN GROUP (ORDER BY n_neg) AS p99,
       max(n_neg) AS max,
       sum(n_neg) AS attachments_total
FROM per;

\copy (WITH per AS (SELECT hotspot_id, count(DISTINCT neg_id) AS n_neg FROM attach GROUP BY hotspot_id) SELECT hotspot_id, n_neg FROM per ORDER BY n_neg DESC) TO '/tmp/2c_neg_per_hotspot.csv' WITH (FORMAT csv, HEADER true)
\echo wrote /tmp/2c_neg_per_hotspot.csv
SQL
echo "== 2c stage 1a done =="
