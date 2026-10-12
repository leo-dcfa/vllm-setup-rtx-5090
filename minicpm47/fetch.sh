#!/usr/bin/env bash
# Serial, throttled fetch (the box routes over Wi-Fi): official int4 weights, config fix, image build.
set -u
export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_XET=1
unset HF_HUB_ENABLE_HF_TRANSFER
REPO=openbmb/MiniCPM-V-4.7-35B-A3B-int4 REV=5a40e94b30baf0da6b07e089c0390735b1632464
DEST=$HOME/.cache/huggingface/local/MiniCPM-V-4.7-35B-A3B-int4
HERE=$(cd "$(dirname "$0")" && pwd)
tries=0
until uvx --from huggingface_hub hf download $REPO --revision $REV --local-dir "$DEST" --max-workers 1; do
  tries=$((tries+1)); [ $tries -ge 5 ] && { echo "!!! GIVING UP"; echo 1 > "$HERE/fetch.exit"; exit 1; }
  echo "!!! failed, retry in 60s"; sleep 60
done
echo "=== weights OK $(date +%T)"; du -sh "$DEST"
python3 "$HERE/fix_configs.py" "$DEST"
docker build -t local/vllm-minicpm47:fe4df3d "$HERE" && echo "=== image OK $(date +%T)"
echo $? > "$HERE/fetch.exit"
