#!/usr/bin/env bash
# 2c stage 1b -- map the negatives (off-hotspot vs co-located) over the positives.
# Step 1 (DB, TEMP-only): rebuild the stage-1a attach table (verbatim 1a shape,
#   which loaded clean) and export the co-located negative ids to /tmp.
# Step 2 (local, analysis env): render the map. Read-only DB. No GPU.
set -euo pipefail

MANIFEST=/tmp/dataset_manifest_20260621T120557Z.csv
HOTSPOT=/config/repos/iws-classifier-lab/experiments/2026-06_prior-aware-retrain/results/positives_hotspot_id_20260621T120557Z.csv
COLO=/tmp/2c_neg_colocated_ids.csv
OUTDIR=/tmp/2c_negmap
JULIA=/config/.julia/juliaup/julia-1.10.11+0.x64.linux.gnu/bin/julia
ANALYSIS=/config/repos/iws-classifier-lab/experiments/2026-06_prior-aware-retrain/analysis
MAPJL=/tmp/plot_negatives.jl

test -f "$MANIFEST" || { echo "manifest missing: $MANIFEST" >&2; exit 1; }
test -f "$HOTSPOT"  || { echo "hotspot csv missing: $HOTSPOT" >&2; exit 1; }
test -f "$MAPJL"    || { echo "map script missing: $MAPJL" >&2; exit 1; }
test -x "$JULIA"    || { echo "julia missing: $JULIA" >&2; exit 1; }
mkdir -p "$OUTDIR"

. "$HOME/.config/secrets.env"
: "${PG_IWS_PASSWORD:?PG_IWS_PASSWORD not set}"
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c timezone=UTC -c statement_timeout=120000'

echo "== exporting co-located negative ids =="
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

\echo == loads ==
SELECT 'man_neg' AS k, count(*) AS v FROM man WHERE label=0
UNION ALL SELECT 'pos_rows', count(*) FROM pos;

CREATE TEMP TABLE neg_geom AS
SELECT m.serial_id, md.geom
FROM man m JOIN metadata md ON md.serial_id = m.serial_id
WHERE m.label = 0;
CREATE INDEX neg_geom_gix ON neg_geom USING gist(geom);

CREATE TEMP TABLE pos_geom AS
SELECT p.serial_id, p.hotspot_id, md.geom
FROM pos p JOIN metadata md ON md.serial_id = p.serial_id;
CREATE INDEX pos_geom_gix ON pos_geom USING gist(geom);

ANALYZE neg_geom;
ANALYZE pos_geom;

CREATE TEMP TABLE attach AS
SELECT DISTINCT n.serial_id AS neg_id, pg.hotspot_id
FROM neg_geom n
JOIN pos_geom pg
  ON ST_Intersects(n.geom, pg.geom) AND NOT ST_Touches(n.geom, pg.geom);

\echo == co-located negatives (expect 14342, matching stage 1a) ==
SELECT count(DISTINCT neg_id) AS neg_colocated FROM attach;

\copy (SELECT DISTINCT neg_id FROM attach ORDER BY neg_id) TO '$COLO' WITH (FORMAT csv, HEADER true)
SQL
echo "co-located ids -> $COLO ($(($(wc -l < "$COLO") - 1)) rows)"

echo "== rendering map =="
"$JULIA" --project="$ANALYSIS" "$MAPJL" "$MANIFEST" "$COLO" "$OUTDIR"
echo "== 2c stage 1b done; artefacts in $OUTDIR =="
ls -l "$OUTDIR"
