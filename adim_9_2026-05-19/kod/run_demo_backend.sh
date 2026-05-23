#!/usr/bin/env bash
# Demo gunu backend — macOS libomp guvenligi icin ortam degiskenleri zorunlu.
set -euo pipefail
cd "$(dirname "$0")/../../backend"
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
