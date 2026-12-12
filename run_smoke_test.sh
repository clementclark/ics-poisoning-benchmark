#!/usr/bin/env bash
# Runs the whole pipeline on a small synthetic plant in a few minutes.
# If this finishes without errors, your setup works and you can move to real data.
set -e
python scripts/00_check_setup.py
python scripts/01_prepare_data.py --dataset synthetic
python scripts/01b_diagnose.py --dataset synthetic
python scripts/02_run_clean.py --dataset synthetic --seeds 2 --fast
python scripts/03_run_poisoning.py --dataset synthetic --seeds 1 --budgets 0.05 --fast
python scripts/04_run_defenses.py --dataset synthetic --seeds 1 --detectors pca ae --fast
python scripts/05_make_figures.py --dataset synthetic
