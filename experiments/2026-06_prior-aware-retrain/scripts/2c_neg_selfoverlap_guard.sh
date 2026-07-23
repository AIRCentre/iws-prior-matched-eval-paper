#!/usr/bin/env bash
# 2c stage 1c (guard) -- candidate-pair probe for the negative self-overlap join.
# Before firing a 126,742-footprint self-join blind: (1) the planner's estimated
# candidate-pair count via EXPLAIN (instant, no execution); (2) the actual count
# of bbox-overlapping negative pairs (a.geom && b.geom), bounded by
# statement_timeout. A timeout here is itself the signal the full refine needs a
# tiled approach. Read-only, TEMP-only. No GPU.
#
# No `set -e`: a bounded-count timeout must still leave the EXPLAIN estimate on
# screen, so we don't abort the script on the psql non-zero exit.
set -uo pipefail

MANIFEST=/tmp/dataset_manifest_20260621T120557Z.csv
test -f "$MANIFEST" || { echo "manifest missing: $MANIFEST" >&2; exit 1; }

. "$HOME/.config/secrets.env"
: "${PG_IWS_PASSWORD:?PG_IWS_PASSWORD not set}"
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c timezone=UTC -c statement_timeout=90000'

psql -h "${PGHOST:?set PGHOST}" -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1 -q <<SQL
\timing on

CREATE TEMP TABLE man(
  serial_id bigint, esa_id text, label int, n_experts int,
  start_time_utc timestamptz, orbit bigint,
  centre_lon double precision, centre_lat double precision, lon_bbox_wrap boolean);
\copy man FROM '$MANIFEST' WITH (FORMAT csv, HEADER true)

CREATE TEMP TABLE neg_geom AS
SELECT m.serial_id, md.geom
FROM man m JOIN metadata md ON md.serial_id = m.serial_id
WHERE m.label = 0;
CREATE INDEX neg_geom_gix ON neg_geom USING gist(geom);
ANALYZE neg_geom;

\echo == neg_geom rows (expect 126742) ==
SELECT count(*) AS neg_rows FROM neg_geom;

\echo == planner estimate for the bbox-overlap self-join (no execution) ==
EXPLAIN (ANALYZE false, COSTS true, FORMAT text)
SELECT count(*)
FROM neg_geom a JOIN neg_geom b
  ON a.serial_id < b.serial_id AND a.geom && b.geom;

\echo == actual candidate-pair count (bbox && , bounded by 90s) ==
SELECT count(*) AS candidate_pairs
FROM neg_geom a JOIN neg_geom b
  ON a.serial_id < b.serial_id AND a.geom && b.geom;
SQL
echo "== guard done =="
