#!/usr/bin/env bash
# Serve a classifier checkpoint with stock vLLM 0.32 and the production flags; returns once it answers.
# Run it from the repo root: the container sees only that folder.
#   GPU=0 PORT=8100 [GPU_MEMORY=0.8] src/classification/serve/serve.sh <checkpoint dir> [extra vllm serve flags]
# The container is cls-$GPU (stop it with docker rm -f cls-$GPU). GPU_MEMORY is vLLM's share of the GPU: 0.8 leaves
# room for other processes on a shared GPU and still holds far more KV cache than classification prompts need.
set -euo pipefail
ckpt=$1; shift

# Omni's chat template prints a system turn sent as a list of parts literally; "string" keeps it plain text, as in
# training. Only for Omni: the other models' photos fail with it.
if grep -q NemotronOmni "$ckpt/config.json"; then set -- --chat-template-content-format string "$@"; fi

gpu=${GPU:-0} port=${PORT:-8100} name=cls-${GPU:-0}
docker rm -f "$name" > /dev/null 2>&1 || true

docker run -d --name "$name" --gpus "\"device=$gpu\"" \
  --ipc=host \
  -p "127.0.0.1:$port:8000" \
  -v "$PWD:$PWD" -w "$PWD" \
  -e HF_HUB_OFFLINE=1 \
  -e OMP_NUM_THREADS=4 \
  --entrypoint vllm classification-vllm:0.32.0 \
  serve "$ckpt" \
  --served-model-name cls \
  --trust-remote-code \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --disable-chunked-mm-input \
  --api-server-count 4 \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --gpu-memory-utilization "${GPU_MEMORY:-0.8}" \
  "$@" > /dev/null

until curl -fs "http://127.0.0.1:$port/v1/models" > /dev/null; do
  [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]] || { docker logs --tail 40 "$name"; exit 1; }
  sleep 5
done
echo "$name: http://127.0.0.1:$port"
