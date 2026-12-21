# ShanghaiTech evaluation with automatic tracks (manuscript Section 5.5, Table 7)

Input: STG-NF data release (AlphaPose poses with automatic tracking, ShanghaiTech test frame masks),
not redistributed here; download from the STG-NF repository (https://github.com/orhir/STG-NF).
Split: weakly supervised split of Zhong et al. (SH_Train.txt / SH_Test.txt), 15% class-stratified
validation holdout from training (seed 2026).

1. `prepare_shanghaitech_windows.py --data-zip data.zip --train-list SH_Train.txt --test-list SH_Test.txt`
   builds the 2 s + 4 s windows with the CHAD feature set (boxes from confident keypoints, 24 fps).
   Result: 22,649 / 3,183 / 21,164 train / val / test windows.
   Sampling note: the integer frame step round(24/10) = 2 samples the 24 fps source at 12 Hz, so each
   20-sample observation spans about 1.6 s (38 frames first-to-last) and windows advance by 10 samples
   (about 0.83 s); the future label interval is 4 s (96 frames). This differs from the 2 s / 1 s CHAD setting
   and is reported as such in the manuscript (Section 5.5).
2. Package scripts were run unchanged except: `run_operating_points.py` FPS, GAP = 24, 26; `--fps 24` for the
   agentic scripts; window-count checks in `compare.py`; and batched kNN queries (`batched_knn.patch`,
   identical scores, verified on CHAD with max abs difference 0.0).
3. `sh_learned.py` -> `sh_learned_seeds.csv` (AUROC/AP and validation-selected hysteresis episode metrics;
   PatchTST two seeds, iTransformer not run).
4. `sh_controller.py` -> `sh_controller_comparison.csv`, `sh_controller_sweep.csv`.
5. `validation_run/compare.py` with SEEDS 41-50 -> `sh_pairid_fusion_10seed_results.csv`.
6. `sh_idbreak.py` -> `sh_idbreak_results.csv`: identity-fragmentation test (new identity every 20/10/5 test
   windows for scoring, memory and control; evaluation on original tracks; settings fixed).
