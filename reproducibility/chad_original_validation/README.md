# CHAD original-validation reproducibility package

Download [TIIS_CHAD_Original_Validation_Reproducibility.zip](TIIS_CHAD_Original_Validation_Reproducibility.zip), extract it, and follow validation_run/README.md for dependencies, commands, and the expected input SHA-256.

The archive contains training and evaluation code, per-seed and mean results, validation and test score CSVs, and reproduced Agentic Memory outputs. Obtain CHAD data from the [official CHAD repository](https://github.com/TeCSAR-UNCC/CHAD) and follow its data terms. CHAD videos, source metadata, input NPZ, and trained checkpoints are excluded from the public archive.

The rerun selects settings on the original 36 validation clips and applies them to the original 152 test clips. Earlier exploratory work examined this test split. The Transformer was retrained on CPU for seeds 41, 42, and 43.
