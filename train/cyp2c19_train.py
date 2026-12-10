"""Train CYP inhibition models using the original ten-fold protocol."""
import argparse
import random
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    accuracy_score, f1_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from torch_geometric.nn import TransformerConv, global_add_pool, global_max_pool
from torch_geometric.loader import DataLoader

CYP_NAME = "cyp2c19"
SEED = 42
BATCH_SIZE = 128
HIDDEN_DIM = 256
EPOCHS = 50
LR = 1e-4
WEIGHT_DECAY = 1e-4
METRICS = ["AUC", "AUPRC", "MCC", "F1", "SE", "SP", "ACC"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INT_PARAMS = dict(n_estimators=2000, learning_rate=0.05, num_leaves=31,
                  random_state=SEED, n_jobs=-1, verbose=-1,
                  objective="binary", metric="auc", is_unbalance=True)


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def add_path_arguments(parser):
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--weight-dir", type=Path)
    parser.add_argument("--source-csv", type=Path)
    parser.add_argument("--source-parquet", type=Path)


def resolve_paths(args):
    root = args.root
    data = args.data_dir or root / "Experiment9 fold10" / "fold" / CYP_NAME
    weight = args.weight_dir or root / "Experiment9 fold10" / "weight" / CYP_NAME
    source = args.source_csv or root / "cyp_data" / f"CYP{CYP_NAME[3:]}_non-inhibitors_inhibitors_SMILES.csv"
    parquet = args.source_parquet or root / "cyp_parquet" / f"{CYP_NAME}_xiao_train_emb.parquet"
    return data, weight, source, parquet


def load_graphs(data):
    # Load only trusted graph and fold files (pickle-based serialization).
    dev = torch.load(data / "graphs.pt", weights_only=False)
    test = torch.load(data / "test_graphs.pt", weights_only=False)
    folds = torch.load(data / "fold_indices.pt", weights_only=False)
    if len(folds) != 10:
        raise ValueError("Expected ten saved folds.")
    return dev, test, folds


def load_features(source, parquet):
    df_full = pd.read_csv(source)
    df_parquet = pd.read_parquet(parquet)
    df_parquet.columns = [re.sub(r"[^\w]", "_", str(c)) for c in df_parquet.columns]
    exclude = ["label", "SMILES", "Unnamed__0", "Unnamed: 0", "index", "labels"]
    clean_exclude = [re.sub(r"[^\w]", "_", c) for c in exclude]
    feat_cols = [c for c in df_parquet.columns if c not in clean_exclude
                 and pd.api.types.is_numeric_dtype(df_parquet[c])]
    X_all = df_parquet[feat_cols].fillna(0)
    y_all = df_full["label"].values
    X_dev, X_test, y_dev, y_test, _, test_idx = train_test_split(
        X_all, y_all, np.arange(len(y_all)), test_size=0.1,
        random_state=SEED, stratify=y_all)
    return (X_dev.reset_index(drop=True), X_test,
            pd.Series(y_dev).reset_index(drop=True).values, y_test,
            df_full, test_idx, feat_cols)


class DGTBlock(nn.Module):
    def __init__(self, hidden_dim, heads=8, dropout=0.2):
        super().__init__()
        self.attn1 = TransformerConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout, edge_dim=4)
        self.attn2 = TransformerConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout, edge_dim=4)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim))
    def forward(self, x, edge_index, edge_attr):
        h1 = self.attn1(x, edge_index, edge_attr)
        h2 = self.attn2(x, edge_index, edge_attr)
        x = self.norm(x + h1 + h2)
        return self.norm(x + self.ffn(x))

class MultiLevelDGTClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.lin_in = nn.Linear(input_dim, hidden_dim)
        self.layer1, self.layer2, self.layer3 = [DGTBlock(hidden_dim, dropout=dropout) for _ in range(3)]
        self.fc = nn.Linear(hidden_dim * 6, 1)
    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = self.lin_in(x)
        embs = []
        for l in [self.layer1, self.layer2, self.layer3]:
            x = l(x, edge_index, edge_attr)
            embs.append(torch.cat([global_add_pool(x, batch), global_max_pool(x, batch)], dim=1))
        final_emb = torch.cat(embs, dim=1)
        return self.fc(final_emb).view(-1), final_emb



def get_preds(model, loader, device):
    model.eval()
    probs, embs, targets = [], [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out, emb = model(data)
            probs.append(torch.sigmoid(out).cpu().numpy())
            embs.append(emb.cpu().numpy())
            targets.append(data.y.view(-1).cpu().numpy())
    return np.concatenate(probs), np.vstack(embs), np.concatenate(targets)

def get_metrics_7f(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "AUC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "SE": tp / (tp + fn) if (tp + fn) > 0 else 0,
        "SP": tn / (tn + fp) if (tn + fp) > 0 else 0,
        "ACC": accuracy_score(y_true, y_pred)
    }



def train_graph_models(dev_graphs, test_graphs, fold_indices, weight):
    dgt_dir, lgbm_dir = weight / "DGT", weight / "LGBM"
    for directory in (dgt_dir, lgbm_dir):
        directory.mkdir(parents=True, exist_ok=True)
    test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False)
    cv_scores = {name: [] for name in ("DGT", "LGBM", "Hybrid")}
    for fold, (train_idx, val_idx) in enumerate(fold_indices, start=1):
        print(f"Graph models: fold {fold}/10")
        train_loader = DataLoader([dev_graphs[i] for i in train_idx], batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader([dev_graphs[i] for i in val_idx], batch_size=BATCH_SIZE, shuffle=False)
        train_fixed_loader = DataLoader([dev_graphs[i] for i in train_idx], batch_size=BATCH_SIZE, shuffle=False)
        model = MultiLevelDGTClassifier(dev_graphs[0].x.shape[1]).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        criterion = nn.BCEWithLogitsLoss()
        best_v_auc = 0
        checkpoint = dgt_dir / f"best_model_f{fold}.pth"
        for epoch in range(EPOCHS):
            model.train()
            for data in train_loader:
                data = data.to(DEVICE)
                optimizer.zero_grad()
                out, _ = model(data)
                loss = criterion(out, data.y.view(-1).float())
                loss.backward()
                optimizer.step()
            v_probs, _, v_targets = get_preds(model, val_loader, DEVICE)
            v_auc = roc_auc_score(v_targets, v_probs)
            if v_auc > best_v_auc:
                best_v_auc = v_auc
                torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
        p_val_dgt, X_val_emb, y_val = get_preds(model, val_loader, DEVICE)
        _, X_tr_emb, y_tr = get_preds(model, train_fixed_loader, DEVICE)
        lgbm = LGBMClassifier(n_estimators=500, learning_rate=0.05, random_state=SEED, verbose=-1)
        lgbm.fit(X_tr_emb, y_tr)
        joblib.dump(lgbm, lgbm_dir / f"lgbm_f{fold}.pkl")
        p_val_lgbm = lgbm.predict_proba(X_val_emb)[:, 1]
        cv_scores["DGT"].append(get_metrics_7f(y_val, p_val_dgt))
        cv_scores["LGBM"].append(get_metrics_7f(y_val, p_val_lgbm))
        cv_scores["Hybrid"].append(get_metrics_7f(y_val, 0.5*p_val_dgt + 0.5*p_val_lgbm))
        # Preserve the original per-fold test-loader iteration: it consumes
        # PyTorch RNG state even without shuffling. Removing it changes later folds.
        # No test metrics are used for training or checkpoint selection.
        _, X_test_emb, _ = get_preds(model, test_loader, DEVICE)
        lgbm.predict_proba(X_test_emb)
    return cv_scores


def train_integrated_model(X_dev, X_test, y_dev, folds, weight):
    model_dir = weight / "LGBM_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    scores = []
    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        model = LGBMClassifier(**INT_PARAMS)
        model.fit(X_dev.iloc[train_idx], y_dev[train_idx])
        joblib.dump(model, model_dir / f"INT-LGBM_Fold{fold}.pkl")
        scores.append(get_metrics_7f(y_dev[val_idx], model.predict_proba(X_dev.iloc[val_idx])[:, 1]))
        model.predict_proba(X_test)
        print(f"INT-LGBM: fold {fold}/10 | AUC: {scores[-1]['AUC']:.4f}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    args = parser.parse_args()
    data, weight, source, parquet = resolve_paths(args)
    seed_everything()
    dev, test, folds = load_graphs(data)
    scores = train_graph_models(dev, test, folds, weight)
    X_dev, X_test, y_dev, _, _, _, _ = load_features(source, parquet)
    scores["INT-LGBM"] = train_integrated_model(X_dev, X_test, y_dev, folds, weight)
    results = weight / "results"
    results.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, values in scores.items():
        for fold, metrics in enumerate(values, start=1):
            rows.append(dict(Model=name, Fold=fold, **metrics))
    pd.DataFrame(rows).to_csv(results / f"{CYP_NAME}_cv_scores.csv", index=False)
    for name, values in scores.items():
        frame = pd.DataFrame(values)
        print(name, {c: f"{frame[c].mean():.4f}±{frame[c].std():.4f}" for c in METRICS})


if __name__ == "__main__":
    main()
