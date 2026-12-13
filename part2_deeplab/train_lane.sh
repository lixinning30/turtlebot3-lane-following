#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./project_python.sh

dataset_dir=${ROBOTPART2_DATASET:-dataset}
run_dir=${ROBOTPART2_RUN:-runs/part2}
prepared_dir=${ROBOTPART2_PREPARED:-prepared}
"$project_python" -m lane_seg.prepare --data "$dataset_dir" --output "$prepared_dir" --allow-incomplete
"$project_python" -m lane_seg.train --manifest "$prepared_dir/manifest.json" --run "$run_dir" \
    --epochs 20 --height 192 --width 256 --batch-size 6 --threads 6 --workers 0 --allow-incomplete "$@"
"$project_python" -m lane_seg.evaluate --checkpoint "$run_dir/best.pt" --manifest "$prepared_dir/manifest.json" --split test \
    --allow-incomplete --by-lighting --output "$run_dir/test_metrics.json"
"$project_python" -m lane_seg.export "$run_dir/best.pt" "$run_dir/lane_model.pt"
