#!/usr/bin/env bash
# build_dataset_manifest.sh — pin the human-validated dataset (iws-3/S2; D09, D10).
#
# Membership: the human verdict decides, ML never does. An image is IN iff its
# latest-per-expert verdicts are unanimously one committed class — all
# verified_positive (label 1) or all verified_negative (label 0). Excluded:
# cross-class human disagreement, any image touched by inconclusive/invalid
# (an abstention is not a class call), and images with no committed verdict.
# Membership is pinned on verifications.created_at <= the as-of, so a re-run with
# the recorded as-of reproduces the exact set as the archive keeps growing.
#
# Usage: build_dataset_manifest.sh [ASOF_ISO8601] [OUTDIR]
#   ASOF   defaults to now (UTC). Pass the recorded as-of to reproduce a pin.
#   OUTDIR defaults to /config/tmp/iws3.
set -euo pipefail
. "$HOME/.config/secrets.env"
: "${PG_IWS_PASSWORD:?PG_IWS_PASSWORD not set}"
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c timezone=UTC -c statement_timeout=120000'

ASOF="${1:-$(date -u +%Y-%m-%dT%H:%M:%S+00)}"
OUTDIR="${2:-/config/tmp/iws3}"
STAMP=$(date -u -d "$ASOF" +%Y%m%dT%H%M%SZ)
mkdir -p "$OUTDIR"
OUT="$OUTDIR/dataset_manifest_${STAMP}.csv"

psql -h "${PGHOST:?set PGHOST}" -p 5432 -U postgres -d iws_dataset -X -v ON_ERROR_STOP=1 \
     -v asof="$ASOF" -q > "$OUT" <<'SQL'
COPY (
  WITH latest AS (
    SELECT DISTINCT ON (image_id, user_id) image_id, verdict
    FROM verifications
    WHERE created_at <= :'asof'::timestamptz
    ORDER BY image_id, user_id, created_at DESC, id DESC
  ),
  bucketed AS (
    SELECT image_id, count(*) AS n_experts,
           bool_or(verdict='verified_positive') AS has_pos,
           bool_or(verdict='verified_negative') AS has_neg,
           bool_or(verdict='inconclusive')      AS has_inc,
           bool_or(verdict='invalid')           AS has_inv
    FROM latest GROUP BY image_id
  )
  SELECT b.image_id AS serial_id,
         m.esa_id,
         CASE WHEN b.has_pos THEN 1 ELSE 0 END AS label,
         b.n_experts,
         m.start_time_utc,
         m.orbit,
         CASE WHEN m.bbox_max_lon_e6 < m.bbox_min_lon_e6
              THEN ( ((m.bbox_min_lon_e6 + m.bbox_max_lon_e6 + 360000000) / 2.0)
                     - CASE WHEN ((m.bbox_min_lon_e6 + m.bbox_max_lon_e6 + 360000000) / 2.0) > 180000000
                            THEN 360000000 ELSE 0 END ) / 1e6
              ELSE (m.bbox_min_lon_e6 + m.bbox_max_lon_e6) / 2.0 / 1e6
         END AS centre_lon,
         (m.bbox_min_lat_e6 + m.bbox_max_lat_e6) / 2.0 / 1e6 AS centre_lat,
         (m.bbox_max_lon_e6 < m.bbox_min_lon_e6) AS lon_bbox_wrap
  FROM bucketed b
  JOIN metadata m ON m.serial_id = b.image_id
  WHERE (b.has_pos AND NOT b.has_neg AND NOT b.has_inc AND NOT b.has_inv)
     OR (b.has_neg AND NOT b.has_pos AND NOT b.has_inc AND NOT b.has_inv)
  ORDER BY label DESC, serial_id
) TO STDOUT WITH (FORMAT csv, HEADER true);
SQL

echo "$ASOF" > "$OUTDIR/dataset_manifest_${STAMP}.asof.txt"
echo "wrote $OUT ($(($(wc -l < "$OUT") - 1)) rows)"
