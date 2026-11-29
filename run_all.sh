#!/usr/bin/env bash
# Reproduce the whole pipeline end to end. Run from the repo root.
set -e
python m1_data/make_splits.py
python m2_baseline/random_forest.py
python m3_deep/resnet18_transfer.py
python m3_deep/cnn_scratch.py
python m4_best_model/analyze.py
python m5_final/make_submission.py
echo "Done. See results/scoreboard.csv and m5_final/submission.csv"
