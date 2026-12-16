#!/usr/bin/env bash
# Run once from the workstation only after physical authorization.
set -euo pipefail
if [[ "$#" != 1 || "$1" != --execute-real ]]; then
    echo "Usage: bash scripts/task1_take3.sh --execute-real" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
host=openarm@thor
name=task1_tube_7cam_v3
remote=scans/task1_take3_20261215
local_dir=../g3vla-workspace/real_robot/$remote
mkdir -p "$local_dir"
setup='set -euo pipefail; cd ~/openarm-runtime; export PATH="$HOME/.local/bin:$PATH" OPENARM_NO_SUDO=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl OPENARM_PRELOAD_REAL2SIM=1'
status=0
ssh -T "$host" "$setup; mkdir ~/$remote; .venv/bin/python -u scripts/task1_take3.py --execute-real 2>&1 | tee ~/$remote/check.log" || status=$?
rsync -a "$host:$remote/" "$local_dir/"
if ssh -T "$host" "test -d ~/openarm-runtime/data/recordings/$name"; then
    mkdir -p "$local_dir/raw"
    rsync -a "$host:openarm-runtime/data/recordings/$name" "$local_dir/raw/"
else
    echo "No recording found. Inspect $local_dir." >&2
    exit 1
fi
if ((status)); then exit "$status"; fi
echo "Inspect $local_dir/{pre,post,hover_*}_*.png. Confirm red flush and upright in bore 1, rack upright and unmoved, yellow and white unchanged."
read -r -p 'Strict visual result (1 for verified success, otherwise 0): ' verdict || verdict=0
if [[ "$verdict" != 1 ]]; then
    echo "0/1 or unverified. Raw take retained, no export or retry."
    exit 0
fi
ssh -T "$host" "$setup; .venv/bin/python -u scripts/task1_take3.py --export-reviewed-success 2>&1 | tee ~/$remote/export.log"
rsync -a "$host:$remote/" "$local_dir/"
bridge="$HOME/.local/bin/py-work-mac"
socket=$("$bridge" status | python3 -c '
import json, sys
s = json.load(sys.stdin)
host = s["hostname"].lower().removesuffix(".local")
if host != "pengyue-macbook-air" or s["home"] != "/Users/pengyue" or s.get("policy") != 1:
    raise SystemExit("Unexpected Mac or bridge policy. Videos retained locally.")
print(s["socket"])
')
for file in task1_take3_front.mp4 task1_take3_4view.mp4; do
    "$bridge" --socket "$socket" put "$local_dir/$file" "/Users/pengyue/Downloads/$file"
done
