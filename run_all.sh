#!/usr/bin/env bash
# Reproduce every number and figure in the report (about 25 min on a 4-core CPU).
set -euo pipefail
cd "$(dirname "$0")"
python -u src/make_split.py                 # leakage-free split -> splits/split.csv
python -u src/train.py --model cnn          # Model A (from scratch)
python -u src/train.py --model resnet18     # Model B (pretrained, fine-tuned)
python -u src/evaluate.py --model cnn
python -u src/evaluate.py --model resnet18
python -u src/compare.py                    # tables -> results/comparison.md
