"""Prepare molecular graphs and stratified folds for five CYP isoforms."""

import os
from pathlib import Path
import torch
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from torch_geometric.data import Data
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "cyp_data"
BASE_SAVE_PATH = ROOT / "fold"
CYP_LIST = ["1a2", "2c9", "2c19", "2d6", "3a4"]

ATOM_LIST = [5, 6, 7, 8, 9, 15, 16, 17, 35, 53, 999]
HYBRID_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.UNSPECIFIED,
]


def smiles_to_graph(s, l):
    """Convert a SMILES string and its label into a PyG graph."""
    mol = Chem.MolFromSmiles(s)
    if not mol:
        return None

    atom_feats = [
        [int(a.GetAtomicNum() == s) for s in ATOM_LIST]
        + [int(a.GetHybridization() == h) for h in HYBRID_LIST]
        + [
            a.GetTotalDegree(),
            a.GetTotalNumHs(),
            a.GetFormalCharge(),
            0.0,
            int(a.GetIsAromatic()),
            int(a.IsInRing()),
        ]
        for a in mol.GetAtoms()
    ]

    e_idx, e_attr = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = [
            float(b.GetBondTypeAsDouble()),
            int(b.GetIsAromatic()),
            int(b.IsInRing()),
            int(b.GetIsConjugated()),
        ]
        e_idx.extend([(i, j), (j, i)])
        e_attr.extend([bf, bf])

    return Data(
        x=torch.tensor(atom_feats, dtype=torch.float),
        edge_index=torch.tensor(e_idx, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(e_attr, dtype=torch.float),
        y=torch.tensor([float(l)], dtype=torch.float),
    )


def main():
    for cyp in CYP_LIST:
        print(f"\nProcessing CYP{cyp.upper()}...")
        current_save_path = os.path.join(BASE_SAVE_PATH, f"cyp{cyp}")
        os.makedirs(current_save_path, exist_ok=True)

        file_name = f"CYP{cyp}.csv"
        csv_full_path = os.path.join(DATA_ROOT, file_name)
        if not os.path.exists(csv_full_path):
            print(f"File not found: {csv_full_path}")
            continue

        df = pd.read_csv(csv_full_path)

        # Stratified 90:10 development / independent test split.
        df_dev, df_test = train_test_split(
            df, test_size=0.1, random_state=42, stratify=df['label']
        )

        # Convert the independent test set and retain original row indices.
        print("Converting Test Set (10%)...")
        test_graphs = []
        test_indices = []
        for idx, row in tqdm(df_test.iterrows(), total=len(df_test)):
            g = smiles_to_graph(row['SMILES'], row['label'])
            if g:
                test_graphs.append(g)
                test_indices.append(idx)

        # Convert the development set and retain original row indices.
        print("Converting Development Set (90%)...")
        dev_graphs = []
        dev_indices = []
        valid_dev_indices = []
        for i, (idx, row) in enumerate(tqdm(df_dev.iterrows(), total=len(df_dev))):
            g = smiles_to_graph(row['SMILES'], row['label'])
            if g:
                dev_graphs.append(g)
                dev_indices.append(idx)
                valid_dev_indices.append(i)

        # Exclude failed graph conversions before generating folds.
        df_dev_filtered = df_dev.iloc[valid_dev_indices].reset_index(drop=True)

        print("Generating 10-Fold for Development Set...")
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        fold_indices = list(skf.split(df_dev_filtered, df_dev_filtered['label']))

        # Save graph lists, fold indices and original CSV row indices.
        torch.save(dev_graphs, os.path.join(current_save_path, "graphs.pt"))
        torch.save(fold_indices, os.path.join(current_save_path, "fold_indices.pt"))
        torch.save(test_graphs, os.path.join(current_save_path, "test_graphs.pt"))
        torch.save(test_indices, os.path.join(current_save_path, "test_indices.pt"))
        torch.save(dev_indices, os.path.join(current_save_path, "dev_indices.pt"))

        print(f"CYP{cyp.upper()} completed:")
        print(f"   - Dev Set: {len(dev_graphs)} samples (10-Fold & dev_indices.pt created)")
        print(f"   - Test Set: {len(test_graphs)} samples (test_indices.pt created)")

    print("\nAll tasks completed!")


if __name__ == "__main__":
    main()
