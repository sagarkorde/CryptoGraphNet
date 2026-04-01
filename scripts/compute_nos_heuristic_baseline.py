"""
=============================================================================
  NOS Heuristic Baseline
=============================================================================
  Purpose:
    Evaluate a standalone Dice/NOS heuristic as a direct link-prediction score
    on cached train/validation/test splits.

  Definition:
    score(u, v) = 2 * |N(u) ∩ N(v)| / (|N(u)| + |N(v)|)

    where N(.) is measured on the undirected train-only graph. If both degrees
    are zero, the score is set to 0.0 so the heuristic matches the standard
    Dice interpretation for undefined zero-degree pairs instead of assigning an
    artificial positive score.

  Reporting:
    - AUC and AP use raw heuristic scores.
    - F1, Accuracy, Precision, and Recall use a fixed threshold of 0.5.
    - The baseline is deterministic, so no seed variance is reported.
=============================================================================
"""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent

DATASETS = {
    "custom_v5": ROOT / "benchmark_checkpoints" / "link_dataset_q1_crypto_fix_v5_trainscale.pkl",
    "elliptic_v4": ROOT / "benchmark_checkpoints_elliptic" / "elliptic_bitcoin_dataset_7d69ae81" / "link_dataset_q1_crypto_fix_v4_opt.pkl",
}


def load_dataset(path: Path) -> Dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def build_train_adj(train_pos: np.ndarray) -> Dict[int, set]:
    adj: Dict[int, set] = defaultdict(set)
    for u, v in train_pos.tolist():
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))
    return adj


def nos_score(adj: Dict[int, set], u: int, v: int) -> float:
    nu = adj.get(int(u), set())
    nv = adj.get(int(v), set())
    du, dv = len(nu), len(nv)
    denom = du + dv
    if denom == 0:
        return 0.0
    if du < dv:
        cn = sum((x in nv) for x in nu)
    else:
        cn = sum((x in nu) for x in nv)
    return (2.0 * cn) / denom


def score_split(adj: Dict[int, set], pos_edges: np.ndarray, neg_edges: np.ndarray):
    pairs = np.concatenate([pos_edges, neg_edges], axis=0)
    y_true = np.concatenate(
        [np.ones(len(pos_edges), dtype=np.int64), np.zeros(len(neg_edges), dtype=np.int64)]
    )
    y_score = np.empty(len(pairs), dtype=np.float32)
    for i, (u, v) in enumerate(pairs.tolist()):
        y_score[i] = nos_score(adj, int(u), int(v))
    return y_true, y_score


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(np.int64)
    return {
        "AUC": round(float(roc_auc_score(y_true, y_score)), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "AP": round(float(average_precision_score(y_true, y_score)), 4),
        "Threshold": float(threshold),
        "PredPosRate": round(float(y_pred.mean()), 4),
    }


def evaluate_dataset(name: str, dataset_path: Path) -> Dict[str, float]:
    ds = load_dataset(dataset_path)
    adj = build_train_adj(ds["train_pos"])
    y_true, y_score = score_split(adj, ds["test_pos"], ds["test_neg"])
    metrics = compute_metrics(y_true, y_score, threshold=0.5)
    metrics["Dataset"] = name
    metrics["TrainEdges"] = int(len(ds["train_pos"]))
    metrics["TestPairs"] = int(len(ds["test_pos"]) + len(ds["test_neg"]))
    return metrics


def main():
    out_dir = ROOT / "benchmark_results" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, path in DATASETS.items():
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found for {name}: {path}")
        rows.append(evaluate_dataset(name, path))

    json_path = out_dir / "nos_heuristic_baseline.json"
    csv_path = out_dir / "nos_heuristic_baseline.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    headers = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for row in rows:
            f.write(",".join(str(row[h]) for h in headers) + "\n")

    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")
    for row in rows:
        print(
            f"{row['Dataset']}: AUC={row['AUC']:.4f} | F1@0.5={row['F1']:.4f} | AP={row['AP']:.4f} | PredPosRate={row['PredPosRate']:.4f}"
        )


if __name__ == "__main__":
    main()
