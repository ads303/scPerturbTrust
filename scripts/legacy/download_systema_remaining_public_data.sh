#!/usr/bin/env bash
set -euo pipefail

# Resumable downloads for the remaining public Systema raw files.
# These are large:
# - K562 GWPS raw single-cell h5ad: ~65.8 GB
# - RPE1 v2 raw single-cell h5ad: ~8.7 GB
#
# Frangieh SCP1064 data are not included here because the Broad Single Cell
# Portal requires an authenticated, time-limited download token.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${ROOT_DIR}/systema/data"

mkdir -p \
  "${DATA_DIR}/replogle_k562_gwps_2022" \
  "${DATA_DIR}/replogle_rpe1_v2_2022"

curl -L --fail --retry 5 --continue-at - \
  -o "${DATA_DIR}/replogle_k562_gwps_2022/K562_gwps_raw_singlecell_01.h5ad" \
  "https://ndownloader.figshare.com/files/35775507"

curl -L --fail --retry 5 --continue-at - \
  -o "${DATA_DIR}/replogle_rpe1_v2_2022/rpe1_raw_singlecell_01.h5ad" \
  "https://ndownloader.figshare.com/files/35775606"

curl -L --fail --retry 5 --continue-at - \
  -o "${DATA_DIR}/replogle_k562_gwps_2022/annotated_embedding_coordinates.csv" \
  "https://ndownloader.figshare.com/files/38349302"

cp \
  "${DATA_DIR}/replogle_k562_gwps_2022/annotated_embedding_coordinates.csv" \
  "${DATA_DIR}/replogle_rpe1_v2_2022/annotated_embedding_coordinates.csv"
