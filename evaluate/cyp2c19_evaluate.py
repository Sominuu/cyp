"""Evaluate saved CYP models; no fitting or checkpoint selection."""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from cyp2c19_train import (
    CYP_NAME, BATCH_SIZE, DEVICE, METRICS, MultiLevelDGTClassifier,
    get_preds, get_metrics_7f, load_graphs, load_features,
    add_path_arguments, resolve_paths, seed_everything,
)


def evaluate(data, weight, source, parquet, gt_branch=None):
    p_gt = 0.5
    # Never infer the isoform of a checkpoint from a fold number alone.
    required = [
        weight / folder / CYP_NAME / pattern.format(fold=k)
        for folder, pattern in (
            ("GT", "best_model_f{fold}.pth"),
            ("GT_LGBM", "lgbm_f{fold}.pkl"),
            ("INT_LGBM", "INT-LGBM_Fold{fold}.pkl"),
        )
        for k in range(1, 11)
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing isoform-specific checkpoints:\n" + "\n".join(missing)
            + "\nINT-LGBM requires the original fitted LightGBM .pkl files. "
            "Do not rename a PyTorch .pth file to .pkl."
        )
    dev, test, folds = load_graphs(data)
    X_dev, X_test, y_dev, y_test, source_df, test_idx, feat_cols = load_features(source, parquet)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False)
    names = ("DGT", "LGBM", "Hybrid", "INT-LGBM")
    cv_scores = {name: [] for name in names}
    test_probs = {name: [] for name in names}
    importances = []
    for fold, (_, val_idx) in enumerate(folds, start=1):
        model = MultiLevelDGTClassifier(dev[0].x.shape[1]).to(DEVICE)
        model.load_state_dict(torch.load(weight / "GT" / CYP_NAME / f"best_model_f{fold}.pth", map_location=DEVICE, weights_only=True))
        lgbm = joblib.load(weight / "GT_LGBM" / CYP_NAME / f"lgbm_f{fold}.pkl")
        integrated = joblib.load(weight / "INT_LGBM" / CYP_NAME / f"INT-LGBM_Fold{fold}.pkl")
        val_loader = DataLoader([dev[i] for i in val_idx], batch_size=BATCH_SIZE, shuffle=False)
        p_val, emb_val, y_val = get_preds(model, val_loader, DEVICE)
        p_test, emb_test, graph_y_test = get_preds(model, test_loader, DEVICE)
        if not np.array_equal(y_val, y_dev[val_idx]) or not np.array_equal(graph_y_test, y_test):
            raise ValueError("Graph and feature labels do not align; check original row order and split.")
        pv_lgbm = lgbm.predict_proba(emb_val)[:, 1]
        pt_lgbm = lgbm.predict_proba(emb_test)[:, 1]
        val = (p_val, pv_lgbm, 0.5*p_val + 0.5*pv_lgbm, integrated.predict_proba(X_dev.iloc[val_idx])[:, 1])
        test_values = (p_test, pt_lgbm, 0.5*p_test + 0.5*pt_lgbm, integrated.predict_proba(X_test)[:, 1])
        for name, pv, pt in zip(names, val, test_values):
            cv_scores[name].append(get_metrics_7f(y_val, pv))
            test_probs[name].append(pt)
        importances.append(integrated.feature_importances_)
        print(f"Evaluated fold {fold}/10")
    results = weight / "results" / CYP_NAME
    results.mkdir(parents=True, exist_ok=True)
    averages = {name: np.mean(values, axis=0) for name, values in test_probs.items()}
    rows = []
    for name in names:
        df = pd.DataFrame(cv_scores[name])
        cv_row = [f"{name} (10-Fold CV)"] + [f"{df[c].mean():.4f}±{df[c].std():.4f}" for c in METRICS]
        metrics = get_metrics_7f(y_test, averages[name])
        test_row = [f"{name} (Independent Test)"] + [f"{metrics[c]:.4f}" for c in METRICS]
        rows.extend([cv_row, test_row])
    report = pd.DataFrame(rows[:6], columns=["Model/Set"] + METRICS)
    report.to_csv(results / f"{CYP_NAME}_final_report.csv", index=False)
    int_rows = [[r[0].replace("INT-LGBM", CYP_NAME.upper())] + r[1:] for r in rows[6:]]
    pd.DataFrame(int_rows, columns=["Setting"] + METRICS).to_csv(results / f"{CYP_NAME}_final_report_lgbm.csv", index=False)
    print(pd.DataFrame(rows, columns=["Model/Set"] + METRICS).to_string(index=False))
    pred = pd.DataFrame(dict(test_index=np.arange(len(y_test)), original_index=test_idx, y_true=y_test))
    for name in names:
        pred[f"{name}_probability"] = averages[name]
        for fold, probs in enumerate(test_probs[name], start=1):
            pred[f"{name}_Fold{fold}_probability"] = probs
    smiles_col = next((c for c in source_df.columns if c.lower() == "smiles"), None)
    if smiles_col is not None:
        pred["SMILES"] = source_df.iloc[test_idx][smiles_col].to_numpy()
    pred.to_csv(results / f"{CYP_NAME}_branch_predictions.csv", index=False, float_format="%.17g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imp = pd.DataFrame(dict(feature=feat_cols, importance=np.mean(importances, axis=0)))
    imp = imp.sort_values("importance", ascending=False).head(20)
    plt.figure(figsize=(10, 8))
    plt.barh(imp["feature"][::-1], imp["importance"][::-1], color="steelblue")
    plt.title(f"Top 20 Features (INT-LGBM - {CYP_NAME.upper()})", fontsize=14, fontweight="bold")
    plt.xlabel("Average Importance over 10 Folds")
    plt.tight_layout()
    plt.savefig(results / f"{CYP_NAME}_top20_features.png", dpi=300)
    plt.close()

    # The supplied excerpt does not define the GT branch; fusion weight is fixed at 0.5.
    # This optional linear fusion is a candidate, not a verified paper implementation.
    if gt_branch is None:
        print("Final GT/INT fusion skipped: original GT branch not supplied.")
        return
    ensemble_probs = [p_gt*g + (1-p_gt)*i for g, i in zip(test_probs[gt_branch], test_probs["INT-LGBM"])]
    final_gt = np.mean(np.stack(test_probs[gt_branch]), axis=0)
    final_int = np.mean(np.stack(test_probs["INT-LGBM"]), axis=0)
    final_ensemble = np.mean(np.stack(ensemble_probs), axis=0)
    final_pred = pd.DataFrame(dict(
        test_index=np.arange(len(y_test)), original_index=test_idx, y_true=y_test,
        GT_probability=final_gt, INT_probability=final_int, y_prob=final_ensemble,
        p_GT=p_gt, default_prediction=(final_ensemble > 0.50).astype(int)))
    if smiles_col is not None:
        final_pred["SMILES"] = pred["SMILES"]
    for fold, probs in enumerate(ensemble_probs, start=1):
        final_pred[f"Fold{fold}_probability"] = probs
    final_pred.to_csv(results / f"{CYP_NAME}_candidate_ensemble_predictions.csv", index=False, float_format="%.17g")
    metrics_rows = []
    for t in (0.5,):
        metrics = get_metrics_7f(y_test, final_ensemble, t)
        metrics["AUROC"] = metrics.pop("AUC")
        metrics_rows.append(dict(Isoform=CYP_NAME.upper(), Threshold=t, **metrics))
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(results / f"{CYP_NAME}_candidate_ensemble_metrics.csv", index=False)
    print(metrics_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("--gt-branch", choices=["DGT", "LGBM", "Hybrid"])
    args = parser.parse_args()
    seed_everything()
    evaluate(*resolve_paths(args), args.gt_branch)


if __name__ == "__main__":
    main()
