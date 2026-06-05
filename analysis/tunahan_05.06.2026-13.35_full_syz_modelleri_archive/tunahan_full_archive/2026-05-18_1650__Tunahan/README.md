# Tunahan Full Experiment Archive

Date: 2026-05-18 16:50 Europe/Istanbul
Owner: Tunahan

This folder is a full archive of the local Tunahan experiment outputs copied from `/Users/ytuna/Desktop/SYZ/outputs`.

## Purpose

Keep a shared, repo-visible history of all major model experiments, metrics, schemas, manifests, prediction smoke checks, and exported model artifacts. This is not a final report folder; it is an experiment record.

## Contents

- `outputs/`: full copied experiment output tree.
- `code/src/`: snapshot of the local experiment scripts used to produce the outputs.
- `preprocessing.md`: summary of preprocessing and validation strategy.
- `params.json`: high-level final model and threshold metadata.

## Current best

See `../../CURRENT_BEST.md`.

## Important output paths

- Integrated night run: `outputs/integrated_tactical_night_run/night_run/`
- Hidden test strategy: `outputs/hidden_test_strategy/night_run/`
- Unified score lab: `outputs/unified_score_lab/`
- Score max: `outputs/score_max/`
- Tactical score sprint: `outputs/tactical_score_sprint/`

## Safety notes

- Training CSV files were not copied into this archive.
- This archive contains large model and prediction artifacts.
- Leakage checks are included under the relevant `metrics/leakage_schema_check.csv` files.
