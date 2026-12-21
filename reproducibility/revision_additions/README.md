# Ten-seed extension of the Pair-ID fusion test (Table 8a)

- transformer_seeds_44_50/: validation and test scores for seeds 44-50, produced with
  validation_run/transformer_export.py (--models transformer --workers 0) on the input NPZ
  (SHA-256 3f257512...c9ce9d). Seeds 41-43 are the archived files.
- Seed 41 retrained in the same environment matched its archived test scores
  (max abs difference 0.008, correlation 0.99999).
- TIIS_10seed_Validation_Seed_Results.csv: validation/compare.py rerun with SEEDS = 41..50.
- bootstrap_pairid.py: paired clip bootstrap (5,000 resamples, seed 2364) of
  Pair-ID minus Transformer, settings fixed. Usage: python bootstrap_pairid.py <package_dir> <out_dir>
- pairid_paired_bootstrap_10seeds.csv: per-seed and mean-over-seed intervals.
Environment: Python 3, PyTorch 2.16.0 (CPU execution), 2 CPU threads.

## Added in the second update
- runtime_decision_layer.py / runtime_results.txt: single-thread timing of feature pooling,
  scoring and the state controller over the 15,528 test windows (selected settings; reproduces
  the archived 1,690 Alert windows). Usage: python runtime_decision_layer.py <package_dir>
- TableS1-S4 CSVs: sensitivity, per-camera, controller-reset and per-seed transfer results
  summarized in Sections 5.2 and 5.4 of the manuscript.

## Graded-cue comparison (Section 6.2)
cue_comparison/: state machine (any non-Normal state as cue) versus a two-threshold rule that adds a
lower cue threshold to the validation-selected hysteresis and EMA-plus-hysteresis alerts (cue threshold
chosen on validation). cue_compare.py reproduces the Table 5 comparators (63/191 and 95/325 test TP/FP).
Paths inside the scripts point to the authors' working directory and the input NPZ; adjust before running.

## Seed-level tests and two-level bootstrap (Section 5.3, abstract)
seed_and_two_level_bootstrap.py / _results.txt: t-interval and Wilcoxon test across the ten seeds, and the
bootstrap that resamples both seeds and test clips (5,000 resamples, seed 2364).
