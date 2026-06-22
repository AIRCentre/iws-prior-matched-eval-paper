-- build_hotspot_edges.sql — true-footprint-overlap edges among the verified
-- positives, the spatial leakage unit (D20). Membership is D17 verbatim, pinned
-- at :asof so the positive set is identical to the manifest by construction;
-- positives only (unanimous verified_positive). geom is the stored
-- MultiPolygon(4326) footprint, so the antimeridian is handled by the split and
-- no manual longitude wrap is needed for the overlap test.
--
-- Emits two files for the union-find in Julia:
--   nodes.csv  every positive (so singletons survive the union)
--   edges.csv  pairs whose footprint interiors overlap
-- Interiors-intersect = ST_Intersects AND NOT ST_Touches: partial overlap or
-- containment, edge-only contact excluded (touching scenes share no pixels).
--
-- run: psql ... -v asof='<iso8601>' -v ON_ERROR_STOP=1 -f build_hotspot_edges.sql

CREATE TEMP TABLE pos AS
WITH latest AS (
  SELECT DISTINCT ON (image_id, user_id) image_id, verdict
  FROM verifications
  WHERE created_at <= :'asof'::timestamptz
  ORDER BY image_id, user_id, created_at DESC, id DESC
),
bucketed AS (
  SELECT image_id,
         bool_or(verdict='verified_positive') AS has_pos,
         bool_or(verdict='verified_negative') AS has_neg,
         bool_or(verdict='inconclusive')      AS has_inc,
         bool_or(verdict='invalid')           AS has_inv
  FROM latest GROUP BY image_id
)
SELECT b.image_id AS serial_id,
       m.geom AS geom,
       m.start_time_utc,
       CASE WHEN m.bbox_max_lon_e6 < m.bbox_min_lon_e6
            THEN ( ((m.bbox_min_lon_e6 + m.bbox_max_lon_e6 + 360000000) / 2.0)
                   - CASE WHEN ((m.bbox_min_lon_e6 + m.bbox_max_lon_e6 + 360000000) / 2.0) > 180000000
                          THEN 360000000 ELSE 0 END ) / 1e6
            ELSE (m.bbox_min_lon_e6 + m.bbox_max_lon_e6) / 2.0 / 1e6
       END AS centre_lon,
       (m.bbox_min_lat_e6 + m.bbox_max_lat_e6) / 2.0 / 1e6 AS centre_lat
FROM bucketed b
JOIN metadata m ON m.serial_id = b.image_id
WHERE b.has_pos AND NOT b.has_neg AND NOT b.has_inc AND NOT b.has_inv;

CREATE INDEX pos_gix ON pos USING gist (geom);
ANALYZE pos;

-- canary: stored footprints should be valid; a non-zero count flags geometry to
-- repair before trusting the overlap join
SELECT count(*) AS invalid_footprints FROM pos WHERE NOT ST_IsValid(geom);

\copy (SELECT serial_id, start_time_utc, centre_lon, centre_lat FROM pos ORDER BY serial_id) TO '/tmp/iws3_hotspot/nodes.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT a.serial_id AS a, b.serial_id AS b FROM pos a JOIN pos b ON a.serial_id < b.serial_id AND ST_Intersects(a.geom, b.geom) AND NOT ST_Touches(a.geom, b.geom)) TO '/tmp/iws3_hotspot/edges.csv' WITH (FORMAT csv, HEADER true)
