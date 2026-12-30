#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
if [[ ${1:-} != --locked ]]; then
    lock=${RESEARCH_LOCK:-"$PWD/.research-compute.lock"}
    exec flock -w 7200 "$lock" "$0" --locked "$@"
fi
shift
output=${1:-results-reproduced}
cpus=$("$PYTHON" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:3])))')
name="qdrant-hybrid-study-$("$PYTHON" -c 'import uuid; print(uuid.uuid4().hex)')"
docker run -d --pull=never --rm --name "$name" --cpuset-cpus "$cpus" --cpus=3 --memory=4g \
    -e QDRANT__TELEMETRY_DISABLED=true -e QDRANT__SERVICE__MAX_WORKERS=3 \
    -e QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS=3 \
    -e QDRANT__STORAGE__PERFORMANCE__MAX_OPTIMIZATION_THREADS=1 \
    -p 127.0.0.1::6333 qdrant/qdrant:v1.21.0 >/dev/null
trap 'docker stop "$name" >/dev/null' EXIT
port=$(docker port "$name" 6333/tcp | cut -d: -f2)
export QDRANT_URL="http://127.0.0.1:$port"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
for _ in $(seq 1 60); do
    if curl --silent --fail "$QDRANT_URL/" >/dev/null; then break; fi
    sleep 1
done
curl --silent --fail "$QDRANT_URL/" >/dev/null
taskset -c "$cpus" "$PYTHON" expanded_study.py --output "$output"
