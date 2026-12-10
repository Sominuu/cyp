# CYP Inhibition Prediction

Implementation of molecular graph and integrated-feature models for CYP1A2, CYP2C9, CYP2C19, CYP2D6, and CYP3A4 inhibition prediction.

## Repository structure

```text
cyp/
├── data/
│   ├── cyp_data/       # CYP1a2.csv, CYP2c9.csv, ...
│   └── cyp_parquet/    # cyp1a2_emb.parquet, ...
├── fold/
│   ├── prepare_graphs.py
│   └── cyp1a2/        # graphs.pt, test_graphs.pt, fold_indices.pt,
│                      # dev_indices.pt, test_indices.pt (for each isoform)
├── train/             # Five isoform-specific training scripts
├── evaluate/          # Five isoform-specific evaluation scripts
├── weight/
│   ├── GT/cyp1a2/      # best_model_f1.pth ... best_model_f10.pth
│   ├── GT_LGBM/cyp1a2/ # lgbm_f1.pkl ... lgbm_f10.pkl
│   └── INT_LGBM/cyp1a2/ # INT-LGBM_Fold1.pkl ... INT-LGBM_Fold10.pkl
├── requirements.txt
└── README.md
```

Repeat the isoform-specific subdirectories for `cyp2c9`, `cyp2c19`, `cyp2d6`, and `cyp3a4`. The checkpoint names alone do not identify an isoform. Organize the original checkpoints by their verified isoform before evaluation. The integrated-feature classifier is a LightGBM model serialized with joblib; a PyTorch `.pth` checkpoint is not a substitute.

## Installation

```bash
git clone https://github.com/Sominuu/cyp.git
cd cyp
python -m pip install -r requirements.txt
```

Use the original software versions and compatible PyTorch/PyTorch Geometric/CUDA builds. The scripts use CUDA when available, otherwise CPU.

## Data and experimental design

CSV files contain `SMILES` and `label` columns. Precomputed integrated-feature Parquet files must preserve the original CSV row order. The original protocol uses a stratified 90:10 development/test split and stratified ten-fold cross-validation on the development set (seed 42). Validation AUROC selects graph checkpoints. The independent test set is not used for checkpoint selection.

Use the provided graph and fold files for reproduction. To regenerate them (overwriting existing files):

```bash
python fold/prepare_graphs.py
```

Graph preparation does not generate the integrated features. The original feature-generation method and software versions should be documented separately if full preprocessing reproduction is required. The existing feature loader reconstructs the stratified split; if graph conversion excluded rows, check alignment before running the experiment.

## Training

```bash
python train/cyp1a2_train.py
```

The script trains the graph transformer (DGT), embedding-based LightGBM, and integrated-feature LightGBM (INT-LGBM). Training overwrites matching checkpoint files. Back up pretrained weights or use `--weight-dir new_weights` to preserve them.

## Evaluation

```bash
python evaluate/cyp1a2_evaluate.py
```

Evaluation loads the pretrained models without fitting and reports fold-level validation summaries and independent test results. For final GT/INT fusion, specify the branch used in the original experiment: `--gt-branch DGT`, `--gt-branch LGBM`, or `--gt-branch Hybrid`. The Hybrid branch combines graph and embedding-based LightGBM probabilities equally. Final GT/INT fusion also uses equal weights. Fold probabilities are averaged and classification uses probability > 0.5. No Youden threshold is used. Without a branch argument the final fusion is skipped.

Replace `cyp1a2` in the script names with the desired isoform. Results are saved to `weight/results/<isoform>/`. All default paths are relative to the repository location, not a personal computer. Optional path arguments are `--root`, `--data-dir`, `--weight-dir`, `--source-csv`, and `--source-parquet`.

## Reproducibility

Use the original row order, graph files, split indices, feature columns, and checkpoints. Numerical results can vary with software and hardware. Only load trusted serialized files. Evaluation requires all three model types for all ten folds of the selected isoform.
