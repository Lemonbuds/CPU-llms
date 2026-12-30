#!/bin/zsh
# Start llama-server with one configuration, wait for it, run bench.py, leave it running.
# usage: NGL=99 sweep.sh TAG MODEL_SHARD1.gguf [extra llama-server args...]
# NGL=0 for the CPU alone. Stops any llama-server on port 8080 first.
TAG=$1; MODEL=$2; shift 2
HERE=${0:A:h}
pkill -f "llama-server.*--port 8080"; sleep 3
llama-server --model "$MODEL" --alias qwen4-35b-a3b --host 127.0.0.1 --port 8080 --ctx-size 131072 \
  --n-gpu-layers ${NGL:-99} --jinja "$@" > "server-$TAG.log" 2>&1 &
for i in {1..180}; do curl -sf localhost:8080/health >/dev/null && break; sleep 2; done
curl -sf localhost:8080/health >/dev/null || { echo "{\"tag\":\"$TAG\",\"error\":\"no start\"}"; exit 1; }
python3 "$HERE/bench.py" 8080 "$TAG" quick
