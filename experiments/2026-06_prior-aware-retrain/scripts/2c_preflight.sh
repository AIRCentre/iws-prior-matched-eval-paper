#!/usr/bin/env bash
# 2c pre-flight: confirm the webtop lab clone state, that the frozen 2c inputs
# are on disk, and that the DB/PostGIS path answers -- before authoring the
# negative-mapping query. Read-only; no writes, no GPU.
set -euo pipefail

LAB=/config/repos/iws-classifier-lab
EXP="$LAB/experiments/2026-06_prior-aware-retrain"
HOTSPOT_CSV="$EXP/results/positives_hotspot_id_20260621T120557Z.csv"
MANIFEST_CSV="$EXP/manifest/dataset_manifest_20260621T120557Z.csv"

echo "== git =="
cd "$LAB"
git fetch -q origin || echo "git fetch failed (network?); local HEAD below may be behind origin"
git log -1 --oneline
git -c color.ui=false status -sb

echo
echo "== frozen 2c inputs =="
if [ -f "$HOTSPOT_CSV" ]; then
  printf 'hotspot_csv  present  %s lines  %s\n' "$(wc -l < "$HOTSPOT_CSV")" "$HOTSPOT_CSV"
else
  echo "hotspot_csv  ABSENT   $HOTSPOT_CSV"
fi
if [ -f "$MANIFEST_CSV" ]; then
  printf 'manifest_csv present  %s lines  %s\n' "$(wc -l < "$MANIFEST_CSV")" "$MANIFEST_CSV"
else
  echo "manifest_csv ABSENT   $MANIFEST_CSV  (would fetch from s3ac/wws-jpinelo)"
fi

echo
echo "== db / postgis =="
. ~/.config/secrets.env
export PGPASSWORD="$PG_IWS_PASSWORD"
export PGOPTIONS='-c statement_timeout=30000'
psql -h "${PGHOST:?set PGHOST}" -p 5432 -U postgres -d iws_dataset -v ON_ERROR_STOP=1 -tA -F' ' <<'SQL'
SELECT 'postgis', extversion FROM pg_extension WHERE extname='postgis';
SELECT 'geom_col', count(*) FROM information_schema.columns WHERE table_name='metadata' AND column_name='geom';
SELECT 'meta_rows', count(*) FROM metadata;
SELECT 'geom_nonnull', count(*) FROM metadata WHERE geom IS NOT NULL;
SQL
echo "== preflight done =="
