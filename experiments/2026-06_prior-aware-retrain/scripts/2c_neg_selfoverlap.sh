#!/usr/bin/env bash
# 2c stage 1c -- negative self footprint-overlap, gap-ladder read + sub-day glue.
# Refine the bbox candidates (guard: ~530k, 3.9s) to true interior overlaps
# (ST_Intersects AND NOT ST_Touches), attach the start_time_utc gap to each
# overlapping pair, and read: (1) the gap-ladder distribution (recurrence vs
# duplication, the D21 echo); (2) the sub-day population (gap < 1 d) -- the only
# leakage glue -- with distinct negatives, max degree (chaining proxy), and a
# off-hotspot-vs-co-located split; (3) export the sub-day edge list for an
# optional component build. Read-only, TEMP-only. No GPU.
set -euo pipefail

MANIFEST=/tmp/dataset_manifest_20260621T120557Z.csv
COLO=/tmp/2c_neg_colocated_ids.csv
SUBDAY=/tmp/2c_neg_subday_edges.csv

test -f "$MANIFEST" || { echo "manifest missing: $MANIFEST" >&2; exit 1; }
test -f "$COLO"     || { echo "colocated-id list missing: $COLO (run 2c_neg_map.sh first)" >&2; exit 1; }

. "$HOME/.config/secrets.env"
: "${PG_IWS_PASSWORD:?PG_IWS_PASSWORD not set}"
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c timezone=UTC -c statement_timeout=180000'

psql -h "${PGHOST:?set PGHOST}" -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1 -q <<SQL
\timing on

CREATE TEMP TABLE man(
  serial_id bigint, esa_id text, label int, n_experts int,
  start_time_utc timestamptz, orbit bigint,
  centre_lon double precision, centre_lat double precision, lon_bbox_wrap boolean);
\copy man FROM '$MANIFEST' WITH (FORMAT csv, HEADER true)

CREATE TEMP TABLE colo(neg_id bigint);
\copy colo FROM '$COLO' WITH (FORMAT csv, HEADER true)

\echo == loads (man_neg expect 126742, colo expect 14342) ==
SELECT 'man_neg' AS k, count(*) AS v FROM man WHERE label=0
UNION ALL SELECT 'colo', count(*) FROM colo;

CREATE TEMP TABLE neg_geom AS
SELECT m.serial_id, md.geom, m.start_time_utc,
       (c.neg_id IS NOT NULL) AS is_colo
FROM man m
JOIN metadata md ON md.serial_id = m.serial_id
LEFT JOIN colo c ON c.neg_id = m.serial_id
WHERE m.label = 0;
CREATE INDEX neg_geom_gix ON neg_geom USING gist(geom);
ANALYZE neg_geom;

\echo == refining bbox candidates to true interior overlaps ==
CREATE TEMP TABLE neg_pairs AS
SELECT a.serial_id AS aid, b.serial_id AS bid,
       abs(extract(epoch FROM (a.start_time_utc - b.start_time_utc))) / 86400.0 AS gap_days,
       a.is_colo AS a_colo, b.is_colo AS b_colo
FROM neg_geom a
JOIN neg_geom b
  ON a.serial_id < b.serial_id AND a.geom && b.geom
WHERE ST_Intersects(a.geom, b.geom) AND NOT ST_Touches(a.geom, b.geom);

\echo == true overlap pairs (cf. 529922 bbox candidates) ==
SELECT count(*) AS true_overlap_pairs FROM neg_pairs;

\echo == gap quantiles (days) over all true-overlap pairs ==
SELECT min(gap_days) AS min,
       percentile_disc(0.05) WITHIN GROUP (ORDER BY gap_days) AS p05,
       percentile_disc(0.25) WITHIN GROUP (ORDER BY gap_days) AS p25,
       percentile_disc(0.50) WITHIN GROUP (ORDER BY gap_days) AS p50,
       percentile_disc(0.75) WITHIN GROUP (ORDER BY gap_days) AS p75,
       percentile_disc(0.95) WITHIN GROUP (ORDER BY gap_days) AS p95,
       max(gap_days) AS max
FROM neg_pairs;

\echo == gap-ladder bins (orbit-repeat marks at ~6 / ~12 / ~24 d) ==
SELECT count(*) FILTER (WHERE gap_days < 1)                        AS d_sub1,
       count(*) FILTER (WHERE gap_days >= 1   AND gap_days < 5)    AS d_1_5,
       count(*) FILTER (WHERE gap_days >= 5   AND gap_days < 7)    AS d_5_7,
       count(*) FILTER (WHERE gap_days >= 7   AND gap_days < 11)   AS d_7_11,
       count(*) FILTER (WHERE gap_days >= 11  AND gap_days < 13)   AS d_11_13,
       count(*) FILTER (WHERE gap_days >= 13  AND gap_days < 23)   AS d_13_23,
       count(*) FILTER (WHERE gap_days >= 23  AND gap_days < 25)   AS d_23_25,
       count(*) FILTER (WHERE gap_days >= 25  AND gap_days < 180)  AS d_25_180,
       count(*) FILTER (WHERE gap_days >= 180)                     AS d_180p
FROM neg_pairs;

\echo == sub-day pairs (the leakage glue): off-hotspot vs co-located ==
SELECT count(*)                                              AS subday_pairs,
       count(*) FILTER (WHERE NOT a_colo AND NOT b_colo)     AS both_offhotspot,
       count(*) FILTER (WHERE a_colo OR b_colo)              AS involves_colocated
FROM neg_pairs WHERE gap_days < 1;

\echo == sub-day graph: distinct negatives and degree (chaining proxy) ==
WITH sd AS (SELECT aid, bid FROM neg_pairs WHERE gap_days < 1),
     deg AS (SELECT nid, count(*) AS d
             FROM (SELECT aid AS nid FROM sd UNION ALL SELECT bid FROM sd) u
             GROUP BY nid)
SELECT count(*) AS distinct_negs_in_subday,
       percentile_disc(0.50) WITHIN GROUP (ORDER BY d) AS median_degree,
       max(d) AS max_degree
FROM deg;

\copy (SELECT aid, bid FROM neg_pairs WHERE gap_days < 1 ORDER BY aid, bid) TO '$SUBDAY' WITH (FORMAT csv, HEADER true)
SQL
echo "sub-day edges -> $SUBDAY ($(($(wc -l < "$SUBDAY") - 1)) rows)"
echo "== 2c stage 1c done =="
