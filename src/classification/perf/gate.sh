#!/usr/bin/env bash
# Throughput gate: serve one classifier checkpoint (serve/serve.sh) on one H200, replay the production cls-2k requests
# with AIPerf, and keep the server log. Pass: >= 16.7 req/s at concurrency 16 (85% of Gemma 3 4B).
#   GPU=0 PORT=8100 src/classification/perf/gate.sh <checkpoint dir> <out dir> [extra vllm serve flags]
#   python3 src/classification/perf/summary.py <out dir>...
set -euo pipefail
ckpt=$(realpath "$1") out=$(realpath -m "$2"); shift 2
port=${PORT:-8100} name=cls-${GPU:-0}
payloads=${PAYLOADS:-/sadata/nikkothari/walmart/wmt-gemma3-4b-classification/runs/perf/payloads/cls-2k.jsonl}
mkdir -p "$out"
"$(dirname "$0")/../serve/serve.sh" "$ckpt" "$@" > /dev/null
for c in ${CONCURRENCY:-1 8 16 64}; do
  docker run --rm --network host -v /sadata:/sadata perf-aiperf:0.13.0 profile -m cls --tokenizer "$ckpt" --tokenizer-trust-remote-code \
    -u "http://127.0.0.1:$port" --endpoint-type raw --custom-endpoint /classify \
    --extra-inputs "response_field:data[*].index" --input-file "$payloads" --custom-dataset-type raw-payload \
    --dataset-sampling-strategy sequential --concurrency "$c" --request-count $((c * 8 > 100 ? c * 8 : 100)) \
    --warmup-request-count $((c > 4 ? c : 4)) --random-seed 42 --ui none --artifact-dir "$out/CON$c" \
    > "$out/CON$c.log" 2>&1 || echo "AIPerf failed at concurrency $c: $out/CON$c.log"
done
docker logs "$name" > "$out/server.log" 2>&1
docker rm -f "$name" > /dev/null
