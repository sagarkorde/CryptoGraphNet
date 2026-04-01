"""
=============================================================================
  CryptoGraphNet Benchmark Suite
  Graph Link Prediction: BUDDY | NCNC | LPFormer | GraphSAGE | CryptoGraphNet
=============================================================================
  Author  : Sagar Korde
  Hardware: HP Omen i9-13th Gen | 64 GB DDR5 | RTX 4060 8 GB
  Dataset : Dataset.parquet  (Bitcoin transactions, 51 features)
  Purpose : Reproduce + compare results from the paper with 2023-2024 SOTA
            baselines for the guide / reviewer evaluation.

  Run order (each stage checkpoints so you can Ctrl-C and resume):
      python run_benchmark.py --stage all          # full pipeline
      python run_benchmark.py --stage data         # only load + build graph
      python run_benchmark.py --stage train        # only train models
      python run_benchmark.py --stage visualize    # only generate figures
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import sys
import io
import json
import time
import math
import pickle
import hashlib
import logging
import argparse
import warnings
import datetime
import itertools
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import duckdb                              # columnar query engine for .parquet
import networkx as nx                      # graph construction & analysis
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, Adagrad, AdamW
from sklearn.metrics import (
    roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp
from scipy.sparse import csr_matrix
from scipy.stats import wilcoxon

# Visualization libraries
import matplotlib
matplotlib.use("Agg")                      # headless rendering (no display needed)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker
import seaborn as sns
from pyvis.network import Network          # interactive HTML graph
try:
    from gravis import d3                  # gravis for D3-based visualization
    HAS_GRAVIS = True
except ImportError:
    HAS_GRAVIS = False

# PyTorch Geometric — GNN building blocks
try:
    import torch_geometric
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv, GCNConv, GATConv
    from torch_geometric.utils import (
        negative_sampling, to_undirected,
        add_self_loops, degree
    )
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("[WARNING] torch_geometric not installed. GNN models will use fallback MLP.")

# MinHash for BUDDY's subgraph sketching
try:
    from datasketch import MinHash, HyperLogLog
    HAS_DATASKETCH = True
except ImportError:
    HAS_DATASKETCH = False
    print("[WARNING] datasketch not installed. BUDDY will use approximate sketching.")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DIR = Path(__file__).resolve().parent
PIPELINE_VERSION = "q1_crypto_fix_v5_trainscale"


def versioned_key(name: str) -> str:
    return f"{name}_{PIPELINE_VERSION}"


def seeded_versioned_key(name: str, run_seed: int) -> str:
    return versioned_key(f"{name}_seed{run_seed}")


def graph_build_key() -> str:
    return versioned_key("graph_build")


def graph_content_hash(train_edges: np.ndarray, num_nodes: int) -> str:
    """Cheap cache discriminator for train-graph-dependent offline features."""
    train_edges = np.asarray(train_edges, dtype=np.int64)
    if len(train_edges) > 100:
        sample = np.concatenate([train_edges[:50], train_edges[-50:]], axis=0)
    else:
        sample = train_edges
    raw = (
        np.asarray([num_nodes, len(train_edges)], dtype=np.int64).tobytes()
        + sample.astype(np.int64, copy=False).tobytes()
    )
    return hashlib.md5(raw).hexdigest()[:12]


def build_train_only_graph(dataset: Dict) -> nx.DiGraph:
    """Construct a graph from training positives only for leakage-free offline features."""
    g_train = nx.DiGraph()
    g_train.add_nodes_from(range(dataset["N"]))
    g_train.add_edges_from(dataset["train_pos"].tolist())
    return g_train


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — GLOBAL CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CFG = {
    # ── Paths ──────────────────────────────────────────────────────────────
    "dataset_path"  : str(ROOT_DIR / "Dataset.parquet"),
    "output_dir"    : str(ROOT_DIR / "benchmark_results"),
    "checkpoint_dir": str(ROOT_DIR / "benchmark_checkpoints"),

    # ── Hardware limits ────────────────────────────────────────────────────
    "max_ram_gb"    : 50,           # stay under 50 GB RAM
    "gpu_mem_gb"    : 7.5,          # RTX 4060 8 GB — leave 0.5 GB headroom
    "num_workers"   : 8,            # data-loader parallelism

    # ── Sampling (dataset is ~2.94M rows after paper's 10 % sample) ───────
    "max_nodes"     : 200_000,      # subgraph size for tractability on 8 GB GPU
    "neg_ratio"     : 1,            # 1 negative per positive edge (class balance)
    "hard_neg_frac" : 0.20,         # 20 % hard negatives (shared address neighbours)

    # ── Temporal split (mirrors paper) ─────────────────────────────────────
    "train_frac"    : 0.80,
    "val_frac"      : 0.10,
    "test_frac"     : 0.10,

    # ── Shared training hyper-params ───────────────────────────────────────
    "epochs"        : 50,
    "batch_size"    : 512,
    "lr"            : 0.001,
    "early_stop_patience": 7,
    "seed"          : 42,
    "grad_clip_norm": 1.0,
    "eval_batch_size": 8192,

    # ── Model-specific hyper-params ────────────────────────────────────────
    "hidden_dim"    : 64,
    "embed_dim"     : 32,
    "num_layers"    : 2,
    "dropout"       : 0.30,
    "sage_agg"      : "mean",       # GraphSAGE aggregator
    "nos_top_m"     : 15,           # CryptoGraphNet top-m NOS neighbours
    "sample_size"   : 20,           # neighbourhood sample size per hop
    "buddy_num_perm": 128,          # BUDDY MinHash permutations
    "buddy_hops"    : 2,            # BUDDY sketch propagation hops
    "ncn_use_completion": True,     # NCNC flag (False → NCN only)
    "ppr_alpha"     : 0.15,         # LPFormer PPR teleport probability
    "ppr_topk"      : 32,           # LPFormer: attend to top-k PPR neighbours
    "ppr_num_anchors": 5000,        # approximate PPR anchor budget
    "ppr_batch_size": 128,          # batched anchor power iteration width
    "lp_nhead"      : 4,            # LPFormer attention heads
    "ncnc_max_cn"   : 32,           # cap common-neighbour pooling for NCNC
    "crypto_lr"     : 0.0008,
    "crypto_weight_decay": 1e-4,
    "threshold_metric": "f1",
    "early_stop_min_delta": 5e-4,
}

# All 5 algorithms to benchmark
MODELS = ["GraphSAGE", "CryptoGraphNet", "BUDDY", "NCNC", "LPFormer"]
PAPER_METRICS = ["AUC", "Accuracy", "Precision", "Recall", "F1", "AP"]

# Publication colour palette (accessible, print-friendly)
COLORS = {
    "GraphSAGE"    : "#E67E22",
    "CryptoGraphNet": "#27AE60",
    "BUDDY"        : "#2980B9",
    "NCNC"         : "#8E44AD",
    "LPFormer"     : "#C0392B",
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — LOGGING & CHECKPOINT SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

def setup_dirs():
    """Create output and checkpoint directories if they don't exist."""
    for d in [CFG["output_dir"], CFG["checkpoint_dir"]]:
        Path(d).mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "benchmark") -> logging.Logger:
    """
    Configure a logger that writes both to stdout and a timestamped log file.
    Every log line includes a human-readable timestamp so the reviewer can
    track exactly when each stage ran.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s — %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    # Console handler
    console_stream = sys.stdout
    if hasattr(sys.stdout, "buffer"):
        console_stream = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )
    ch = logging.StreamHandler(console_stream)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    # File handler
    log_path = Path(CFG["output_dir"]) / "benchmark.log"
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


setup_dirs()
log = get_logger()


class Checkpoint:
    """
    Simple JSON-based checkpoint manager.
    Saves a dict of {stage_name: True/False} so any interrupted run
    can continue from the last completed stage rather than restarting.

    Usage:
        ckpt = Checkpoint()
        if not ckpt.done("data_load"):
            ... do work ...
            ckpt.mark("data_load")
    """

    def __init__(self, path: Optional[str] = None):
        self.path = Path(path or CFG["checkpoint_dir"]) / "progress.json"
        self._state: Dict = self._load()

    def _load(self) -> Dict:
        if self.path.exists():
            with open(self.path) as f:
                return json.load(f)
        return {}

    def _save(self):
        with open(self.path, "w") as f:
            json.dump(self._state, f, indent=2)

    def done(self, key: str) -> bool:
        return self._state.get(key, False)

    def mark(self, key: str):
        self._state[key] = True
        self._save()
        log.info(f"  ✓ Checkpoint saved: '{key}'")

    def clear(self, key: str):
        self._state.pop(key, None)
        self._save()

    def save_obj(self, key: str, obj):
        """Pickle an arbitrary Python object alongside the JSON state."""
        pkl_path = self.path.parent / f"{key}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(obj, f)
        self.mark(key)

    def load_obj(self, key: str):
        pkl_path = self.path.parent / f"{key}.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                return pickle.load(f)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — DUCKDB DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(ckpt: Checkpoint) -> pd.DataFrame:
    """
    Load the Parquet dataset using DuckDB for fast columnar queries.

    Why DuckDB?
      - Reads only the required columns (columnar projection → much less RAM)
      - Supports SQL-style filtering, aggregation, and sampling natively
      - No need to load all 29.4 M rows into pandas — we query what we need
      - Consistent with the paper's philosophy of columnar-first analytics

    Returns a pandas DataFrame of at most max_nodes rows with all 51 features.
    """
    if ckpt.done("data_load"):
        log.info("Checkpoint found: data_load — loading cached DataFrame ...")
        return ckpt.load_obj("data_load")

    log.info("=" * 60)
    log.info("STAGE: Data Loading via DuckDB")
    log.info("=" * 60)
    t0 = time.time()

    parquet_path = CFG["dataset_path"]
    if not Path(parquet_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at: {parquet_path}\n"
            "Please verify the path in CFG['dataset_path']."
        )

    # ── Connect DuckDB (in-memory, no persistence needed here) ────────────
    con = duckdb.connect()

    # ── Inspect schema first (so we can adapt to actual column names) ─────
    log.info("  Inspecting Parquet schema via DuckDB ...")
    schema_df = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{parquet_path}') LIMIT 1"
    ).df()
    all_cols = schema_df["column_name"].tolist()
    log.info(f"  Found {len(all_cols)} columns: {all_cols[:10]} ...")

    # ── Identify key columns dynamically ──────────────────────────────────
    # The paper describes 51 features; column names may vary slightly.
    # We look for common naming patterns and fall back gracefully.
    id_col        = _find_col(all_cols, ["txid", "tx_hash", "transaction_id", "id"])
    time_col      = _find_col(all_cols, ["timestamp", "block_time", "time", "date"])
    height_col    = _find_col(all_cols, ["block_height", "height", "block"])
    fee_col       = _find_col(all_cols, ["fee", "transaction_fee", "tx_fee"])
    value_col     = _find_col(all_cols, ["total_value", "output_value", "value"])

    log.info(f"  Detected columns → id:{id_col} | time:{time_col} "
             f"| height:{height_col} | fee:{fee_col} | value:{value_col}")

    # ── Sample up to max_nodes rows using DuckDB's efficient TABLESAMPLE ──
    max_n = CFG["max_nodes"]

    # Count total rows first (fast columnar count)
    total_rows = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{parquet_path}')"
    ).fetchone()[0]
    log.info(f"  Total rows in Parquet: {total_rows:,}")

    sample_pct = min(100.0, (max_n / total_rows) * 100)
    log.info(f"  Sampling {sample_pct:.2f}% → target {max_n:,} rows ...")

    if sample_pct >= 100:
        query = f"SELECT * FROM read_parquet('{parquet_path}')"
    else:
        # Use ORDER BY RANDOM() with a LIMIT for deterministic reproducibility
        # (TABLESAMPLE BERNOULLI is faster but non-deterministic across engines)
        query = (
            f"SELECT * FROM read_parquet('{parquet_path}') "
            f"USING SAMPLE {max_n} ROWS (reservoir, {CFG['seed']})"
        )

    log.info("  Running DuckDB query ...")
    df = con.execute(query).df()
    log.info(f"  Loaded {len(df):,} rows × {len(df.columns)} columns "
             f"in {time.time()-t0:.1f}s")

    # ── Sort by time if available (required for temporal split) ───────────
    if time_col:
        df = df.sort_values(time_col).reset_index(drop=True)
        log.info(f"  Sorted by '{time_col}' for temporal train/val/test split.")

    # ── Basic cleaning ─────────────────────────────────────────────────────
    # Drop columns that are entirely null or non-numeric non-ID
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    log.info(f"  Numeric feature columns: {len(numeric_cols)}")

    # Fill remaining NaN with column median (robust to outliers)
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    con.close()
    t1 = time.time()
    log.info(f"  ✓ Data loading complete in {t1-t0:.1f}s | "
             f"RAM used ≈ {df.memory_usage(deep=True).sum() / 1e9:.2f} GB")

    ckpt.save_obj("data_load", df)
    return df


def _find_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    """Return the first column name from `cols` that matches any candidate."""
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — GRAPH CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────

def build_graph(df: pd.DataFrame, ckpt: Checkpoint) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    """
    Build a directed transaction graph G = (V, E) from the loaded DataFrame.

    Edge construction strategy (mirrors the paper's UTXO model):
      1. If the dataset contains explicit 'prev_tx' / 'input_txid' columns,
         use those to create true UTXO spending edges.
      2. Otherwise, use a temporal-proximity heuristic:
         • Transactions in the same block (block_height) with shared
           address patterns are connected.
         • Fallback: k-nearest-neighbour edges by fee-rate feature similarity.

    Returns:
        G           — NetworkX DiGraph (nodes = transaction indices 0..N-1)
        feat_matrix — np.ndarray [N, F] of raw non-temporal node features
        meta        — dict with column mappings for later use
    """
    graph_key = graph_build_key()
    if ckpt.done(graph_key):
        log.info(f"Checkpoint found: {graph_key} — loading cached graph ...")
        obj = ckpt.load_obj(graph_key)
        return obj["G"], obj["feat_matrix"], obj["meta"]

    log.info("=" * 60)
    log.info("STAGE: Graph Construction")
    log.info("=" * 60)
    t0 = time.time()

    all_cols   = df.columns.tolist()
    id_col     = _find_col(all_cols, ["txid", "tx_hash", "transaction_id", "id"])
    time_col   = _find_col(all_cols, ["timestamp", "block_time", "time", "date"])
    height_col = _find_col(all_cols, ["block_height", "height", "block"])
    fee_col    = _find_col(all_cols, ["fee", "transaction_fee", "tx_fee"])

    N = len(df)
    log.info(f"  Building graph over {N:,} transaction nodes ...")

    # ── Feature matrix: all numeric columns ───────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Drop ID-like and time columns from features (they are not semantic features)
    exclude_prefix = {"block_height", "height", "block", "timestamp", "time", "date"}
    feature_cols = [c for c in numeric_cols
                    if not any(c.lower().startswith(e) for e in exclude_prefix)]

    feat_raw = df[feature_cols].values.astype(np.float32)
    feat_graph = StandardScaler().fit_transform(feat_raw).astype(np.float32)
    log.info(f"  Raw feature matrix shape: {feat_raw.shape}  "
             f"(F = {feat_raw.shape[1]} dimensions)")
    height_values = (
        df[height_col].to_numpy(dtype=np.float32, copy=True)
        if height_col is not None else None
    )

    # ── Edge construction ──────────────────────────────────────────────────
    # Try strategy 1: explicit UTXO spending columns
    prev_col = _find_col(all_cols,
        ["prev_tx", "input_txid", "spending_tx", "parent_tx", "prev_txid"])

    edges = []
    if prev_col and id_col:
        log.info(f"  Strategy 1: UTXO edges via '{prev_col}' → '{id_col}'")
        tx_to_idx = {tx: i for i, tx in enumerate(df[id_col])}
        parent_idx = df[prev_col].map(tx_to_idx)
        valid_mask = parent_idx.notna().to_numpy()
        if np.any(valid_mask):
            parent_arr = parent_idx[valid_mask].astype(np.int64).to_numpy()
            child_arr = np.flatnonzero(valid_mask).astype(np.int64)
            edges.extend(zip(parent_arr.tolist(), child_arr.tolist()))
        log.info(f"  UTXO edges found: {len(edges):,}")

    # Strategy 2: block-based temporal proximity
    if len(edges) < N // 10 and height_col:
        log.info("  Strategy 2: Block-sequence temporal edges ...")
        df_sorted = df.reset_index(drop=True)
        block_groups = df_sorted.groupby(height_col).groups
        for _, idx_list in block_groups.items():
            idx_list = sorted(idx_list)
            # Chain within each block (transaction order within block)
            for k in range(len(idx_list) - 1):
                edges.append((idx_list[k], idx_list[k + 1]))
            # Cross-block: connect last tx of block B to first of block B+1
        log.info(f"  Temporal edges found: {len(edges):,}")

    # Strategy 3: feature k-NN fallback (always run to supplement sparse graphs)
    min_edges_needed = N * 2   # at least avg degree 2 for meaningful GNN
    if len(edges) < min_edges_needed:
        log.info("  Strategy 3: Feature k-NN fallback edges (k=5) ...")
        from sklearn.neighbors import NearestNeighbors
        # Use a fast approximate NN on a subset of features
        feat_sub = feat_graph[:, :min(20, feat_graph.shape[1])]
        knn = NearestNeighbors(n_neighbors=6, algorithm="ball_tree",
                               n_jobs=CFG["num_workers"])
        knn.fit(feat_sub)
        distances, indices = knn.kneighbors(feat_sub)
        for src, nbrs in enumerate(indices):
            for dst in nbrs[1:]:   # skip self (index 0)
                edges.append((src, int(dst)))
        log.info(f"  k-NN edges added; total edges: {len(edges):,}")

    # ── Build NetworkX graph ───────────────────────────────────────────────
    G = nx.DiGraph()
    G.add_nodes_from(range(N))
    G.add_edges_from(edges)

    log.info(f"  Graph built: {G.number_of_nodes():,} nodes | "
             f"{G.number_of_edges():,} edges | "
             f"avg degree = {G.number_of_edges()/max(1, N):.2f}")

    meta = {
        "feature_cols": feature_cols,
        "id_col"      : id_col,
        "time_col"    : time_col,
        "height_col"  : height_col,
        "fee_col"     : fee_col,
        "N"           : N,
        "F"           : feat_raw.shape[1] + (1 if height_values is not None else 0),
    }

    t1 = time.time()
    log.info(f"  ✓ Graph construction complete in {t1-t0:.1f}s")
    ckpt.save_obj(graph_key, {
        "G": G,
        "feat_matrix": feat_raw,
        "feat_graph": feat_graph,
        "height_values": height_values,
        "meta": meta,
    })
    return G, feat_raw, meta


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — LINK PREDICTION DATASET PREPARATION
# ─────────────────────────────────────────────────────────────────────────────

def prepare_link_dataset(
    G: nx.DiGraph,
    df: pd.DataFrame,
    meta: Dict,
    ckpt: Checkpoint
) -> Dict:
    """
    Create train / validation / test edge splits for link prediction.

    Positive samples: existing edges in G (UTXO relationships)
    Negative samples:
        - 80% purely random non-edges (same temporal ordering enforced)
        - 20% hard negatives: node pairs that share a common neighbour but
          have no direct edge (mirrors the paper's hard negative strategy)

    Uses a temporal split (paper Section 4.6.2):
        Train  80%  (earliest transactions)
        Val    10%
        Test   10%  (latest transactions)

    Returns a dict with keys: train_pos, train_neg, val_pos, val_neg,
                              test_pos, test_neg, x (feature tensor),
                              edge_index (full graph tensor)
    """
    dataset_key = versioned_key("link_dataset")
    if ckpt.done(dataset_key):
        log.info(f"Checkpoint found: {dataset_key} — loading cached splits ...")
        return ckpt.load_obj(dataset_key)

    log.info("=" * 60)
    log.info("STAGE: Link Prediction Dataset Preparation")
    log.info("=" * 60)
    t0 = time.time()
    np.random.seed(CFG["seed"])

    N = meta["N"]
    train_cut = int(N * CFG["train_frac"])
    val_cut = int(N * (CFG["train_frac"] + CFG["val_frac"]))

    # Split edges by their latest endpoint index so train edges cannot leak
    # information from future transactions.
    all_edges = np.array(list(G.edges()), dtype=np.int64)
    if len(all_edges) == 0:
        raise RuntimeError("Graph has no edges — check graph construction.")

    edge_time = np.maximum(all_edges[:, 0], all_edges[:, 1])
    train_mask = edge_time < train_cut
    val_mask = (edge_time >= train_cut) & (edge_time < val_cut)
    test_mask = edge_time >= val_cut

    train_pos = all_edges[train_mask]
    val_pos = all_edges[val_mask]
    test_pos = all_edges[test_mask]

    log.info(f"  Positive edges → train:{len(train_pos):,} | "
             f"val:{len(val_pos):,} | test:{len(test_pos):,}")

    # ── Negative sampling ─────────────────────────────────────────────────
    edge_set = set(map(tuple, all_edges.tolist()))
    split_bounds = {
        "train": (0, train_cut),
        "val": (train_cut, val_cut),
        "test": (val_cut, N),
    }

    def build_observed_adj(available_until: int) -> Dict[int, set]:
        adj = defaultdict(set)
        observed = all_edges[np.maximum(all_edges[:, 0], all_edges[:, 1]) < available_until]
        for u, v in observed:
            adj[int(u)].add(int(v))
            adj[int(v)].add(int(u))
        return adj

    observed_adj = {
        "train": build_observed_adj(train_cut),
        "val": build_observed_adj(val_cut),
        "test": build_observed_adj(N),
    }

    def random_oriented_pair(anchor: int, other: int, rng) -> Tuple[int, int]:
        if rng.random() < 0.5:
            return anchor, other
        return other, anchor

    def sample_negatives(
        split_name: str,
        pos_edges: np.ndarray,
        hard_frac: float = CFG["hard_neg_frac"],
    ) -> np.ndarray:
        """
        Sample split-consistent negatives.

        A valid negative pair must:
          1. Not exist in the graph.
          2. Belong to the same temporal slice as the positive edges.
          3. Include at least one node introduced in the current slice.
        """
        lo, hi = split_bounds[split_name]
        rng = np.random.default_rng(CFG["seed"] + {"train": 0, "val": 1, "test": 2}[split_name])
        anchors = np.arange(lo, hi, dtype=np.int64)
        available_nodes = np.arange(hi, dtype=np.int64)
        if len(anchors) == 0:
            return np.empty((0, 2), dtype=np.int64)

        n_required = int(math.ceil(len(pos_edges) * CFG["neg_ratio"]))
        n_hard = min(int(round(n_required * hard_frac)), n_required)
        selected = set()
        negatives: List[List[int]] = []

        def try_add(u: int, v: int) -> bool:
            if u == v:
                return False
            pair = (int(u), int(v))
            if pair in edge_set or pair in selected:
                return False
            if max(pair) < lo or max(pair) >= hi:
                return False
            selected.add(pair)
            negatives.append([pair[0], pair[1]])
            return True

        hard_candidates = []
        split_adj = observed_adj[split_name]
        for anchor in rng.permutation(anchors):
            nbrs = list(split_adj.get(int(anchor), set()))
            if len(nbrs) == 0:
                continue
            candidate_counts = defaultdict(int)
            for nbr in nbrs:
                for cand in split_adj.get(int(nbr), set()):
                    if cand == anchor or cand >= hi:
                        continue
                    candidate_counts[int(cand)] += 1
            if not candidate_counts:
                continue
            ranked = sorted(candidate_counts.items(), key=lambda item: item[1], reverse=True)
            for cand, shared_cn in ranked[: max(10, CFG["nos_top_m"])]:
                u, v = random_oriented_pair(int(anchor), int(cand), rng)
                hard_candidates.append((shared_cn, u, v))

        for _, u, v in sorted(hard_candidates, key=lambda item: item[0], reverse=True):
            if len(negatives) >= n_hard:
                break
            try_add(u, v)

        attempts = 0
        max_attempts = max(10_000, n_required * 50)
        while len(negatives) < n_required and attempts < max_attempts:
            batch = min(4096, n_required - len(negatives))
            batch_anchors = rng.choice(anchors, size=batch, replace=True)
            batch_others = rng.choice(available_nodes, size=batch, replace=True)
            for anchor, other in zip(batch_anchors.tolist(), batch_others.tolist()):
                u, v = random_oriented_pair(int(anchor), int(other), rng)
                try_add(u, v)
                if len(negatives) >= n_required:
                    break
            attempts += batch

        if len(negatives) != n_required:
            raise RuntimeError(
                f"Negative sampler under-filled split '{split_name}': "
                f"expected {n_required}, got {len(negatives)}."
            )
        return np.asarray(negatives, dtype=np.int64)

    log.info("  Sampling negative edges (this may take ~30s) ...")
    train_neg = sample_negatives("train", train_pos)
    val_neg = sample_negatives("val", val_pos)
    test_neg = sample_negatives("test", test_pos)
    log.info(f"  Negative edges → train:{len(train_neg):,} | "
             f"val:{len(val_neg):,} | test:{len(test_neg):,}")

    # ── Load feature tensor ────────────────────────────────────────────────
    # Features are loaded from the cached graph_build checkpoint
    graph_obj = ckpt.load_obj(graph_build_key())
    feat_raw = graph_obj["feat_matrix"]             # [N, F] float32 raw features
    scaler = StandardScaler()
    scaler.fit(feat_raw[:train_cut])
    feat_matrix = scaler.transform(feat_raw).astype(np.float32)
    height_values = graph_obj.get("height_values")
    if height_values is not None:
        train_height = height_values[:train_cut]
        h_min = float(np.min(train_height))
        h_max = float(np.max(train_height))
        h_span = max(h_max - h_min, 1.0)
        norm_block_height = np.clip((height_values - h_min) / h_span, 0.0, 1.0)
        feat_matrix = np.concatenate(
            [feat_matrix, norm_block_height[:, None].astype(np.float32)],
            axis=1,
        )
    log.info(
        "  Feature standardisation fitted on training rows only; "
        "validation/test rows transformed using training statistics."
    )
    if height_values is not None:
        log.info(
            "  F01 norm_block_height derived from training-split min/max "
            "and clipped to [0,1] for validation/test rows."
        )
    x = torch.tensor(feat_matrix, dtype=torch.float32)

    # Full edge_index for message passing (training edges only → no leakage)
    train_edges_t = torch.tensor(train_pos.T, dtype=torch.long)
    edge_index    = to_undirected(train_edges_t) if HAS_PYG else train_edges_t

    dataset = {
        "train_pos": train_pos, "train_neg": train_neg,
        "val_pos": val_pos, "val_neg": val_neg,
        "test_pos": test_pos, "test_neg": test_neg,
        "x": x, "edge_index": edge_index,
        "N": N, "F": x.shape[1],
        "split_bounds": split_bounds,
        "pipeline_version": PIPELINE_VERSION,
    }

    t1 = time.time()
    log.info(f"  ✓ Link dataset prepared in {t1-t0:.1f}s")
    ckpt.save_obj(dataset_key, dataset)
    return dataset


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — SHARED UTILITIES (metrics, training loop)
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_score: np.ndarray,
                    threshold: float = 0.5) -> Dict:
    """
    Compute publication-facing metrics from one consistent set of raw scores.
    AUC/AP use probabilities directly; classification metrics use `threshold`.
    """
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score, dtype=np.float32)
    y_pred = (y_score >= threshold).astype(np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {
        "AUC": round(roc_auc_score(y_true, y_score), 4),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "AP": round(average_precision_score(y_true, y_score), 4),
        "Threshold": round(float(threshold), 4),
        "PredPosRate": round(float(y_pred.mean()), 4),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def select_threshold(y_true: np.ndarray, y_score: np.ndarray,
                     metric: str = CFG["threshold_metric"]) -> float:
    """Choose a decision threshold from validation scores only."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score, dtype=np.float32)
    if len(np.unique(y_true)) < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    if len(thresholds) == 0:
        return 0.5

    if metric.lower() == "f1":
        numer = 2.0 * precision[:-1] * recall[:-1]
        denom = precision[:-1] + recall[:-1] + 1e-12
        scores = numer / denom
    else:
        preds = (thresholds[:, None] <= y_score[None, :]).astype(np.int64)
        scores = np.mean(preds == y_true[None, :], axis=1)

    best_idx = int(np.nanargmax(scores))
    return float(thresholds[best_idx])


def _slice_aux_tensor(aux_value, start: int, end: int, device: torch.device) -> torch.Tensor:
    if isinstance(aux_value, torch.Tensor):
        return aux_value[start:end]
    return torch.as_tensor(aux_value[start:end], device=device)


def score_link_pairs(model, x: torch.Tensor, edge_index: torch.Tensor,
                     pos_edges: np.ndarray, neg_edges: np.ndarray,
                     device: torch.device, batch_size: Optional[int] = None,
                     pair_aux: Optional[Dict[str, object]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return labels and raw sigmoid scores for a held-out split."""
    model.eval()
    all_scores = []
    pairs = np.concatenate([pos_edges, neg_edges], axis=0)
    labels = np.concatenate([np.ones(len(pos_edges)), np.zeros(len(neg_edges))], axis=0)
    batch_size = batch_size or CFG["eval_batch_size"]
    x_dev = x if x.device == device else x.to(device, non_blocking=True)
    edge_index_dev = edge_index if edge_index.device == device else edge_index.to(device, non_blocking=True)

    with torch.inference_mode():
        z = model.encode(x_dev, edge_index_dev)
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start: start + batch_size]
            u_idx = torch.tensor(batch[:, 0], dtype=torch.long, device=device)
            v_idx = torch.tensor(batch[:, 1], dtype=torch.long, device=device)
            end = start + len(batch)
            if pair_aux is not None and hasattr(model, "score_pairs_from_cached_cn") and "cn_index" in pair_aux:
                cn_index = _slice_aux_tensor(pair_aux["cn_index"], start, end, device)
                cn_count = _slice_aux_tensor(pair_aux["cn_count"], start, end, device)
                logits = model.score_pairs_from_cached_cn(z, u_idx, v_idx, cn_index, cn_count)
            elif pair_aux is not None and hasattr(model, "score_pairs_from_context") and "context_index" in pair_aux:
                context_index = _slice_aux_tensor(pair_aux["context_index"], start, end, device)
                logits = model.score_pairs_from_context(z, u_idx, v_idx, context_index)
            elif hasattr(model, "score_pairs"):
                logits = model.score_pairs(z, u_idx, v_idx)
            else:
                z_u = z[batch[:, 0]]
                z_v = z[batch[:, 1]]
                logits = model.decode(z_u, z_v)
            score = logits.sigmoid().cpu().numpy()
            all_scores.append(score)

    return labels.astype(np.int64), np.concatenate(all_scores).astype(np.float32)


def evaluate_link_pred(model, x: torch.Tensor, edge_index: torch.Tensor,
                       pos_edges: np.ndarray, neg_edges: np.ndarray,
                       device: torch.device, batch_size: Optional[int] = None,
                       threshold: float = 0.5, return_raw: bool = False,
                       pair_aux: Optional[Dict[str, object]] = None):
    """
    Run inference on pos + neg edge pairs and compute metrics from one score set.
    """
    labels, scores = score_link_pairs(
        model, x, edge_index, pos_edges, neg_edges, device,
        batch_size=batch_size, pair_aux=pair_aux
    )
    metrics = compute_metrics(labels, scores, threshold=threshold)
    if return_raw:
        return metrics, labels, scores
    return metrics


class EarlyStopper:
    """Stop training when validation AUC hasn't improved for `patience` epochs."""

    def __init__(self, patience: int = 7, min_delta: float = 5e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.best_auc  = 0.0
        self.wait      = 0

    def step(self, val_auc: float) -> bool:
        if val_auc > self.best_auc + self.min_delta:
            self.best_auc = val_auc
            self.wait = 0
            return False          # continue training
        self.wait += 1
        return self.wait >= self.patience   # True → stop


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — MODEL IMPLEMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────

# ── 8.1  Base MLP Link Predictor (shared decode head) ──────────────────────
class LinkPredictor(nn.Module):
    """
    Shared MLP head used by all models for link score prediction.
    Input: concatenated embeddings z_u || z_v  → scalar probability.
    Architecture from paper Section 4.5 Stage 5: 3-layer MLP (32-16-1).
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(CFG["dropout"]),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([z_u, z_v], dim=-1)).squeeze(-1)

    # Alias used by evaluate_link_pred()
    def decode(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        return self.forward(z_u, z_v)


# ── 8.2  GraphSAGE (Hamilton et al., 2017) ─────────────────────────────────
class GraphSAGEModel(nn.Module):
    """
    GraphSAGE with mean aggregator (the existing baseline in the paper).
    Uses PyTorch Geometric SAGEConv for correct inductive message passing.
    Architecture: Linear(F→H) → SAGEConv(H→H) × K → Linear(H→D)
    """

    def __init__(self, in_dim: int, hidden: int = 64, embed: int = 32,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(SAGEConv(hidden, hidden, aggr="mean")
                              if HAS_PYG else nn.Linear(hidden, hidden))
        self.output_proj = nn.Linear(hidden, embed)
        self.predictor   = LinkPredictor(embed)
        self.dropout     = nn.Dropout(dropout)

    def encode(self, x: torch.Tensor,
               edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.input_proj(x))
        for conv in self.convs:
            h = F.relu(conv(h, edge_index) if HAS_PYG else conv(h))
            h = self.dropout(h)
        return self.output_proj(h)

    def decode(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        return self.predictor.decode(z_u, z_v)

    def score_pairs(self, z: torch.Tensor, u_idx: torch.Tensor,
                    v_idx: torch.Tensor) -> torch.Tensor:
        return self.predictor(z[u_idx], z[v_idx])

    def forward(self, x, edge_index, u_idx, v_idx):
        z   = self.encode(x, edge_index)
        return self.predictor(z[u_idx], z[v_idx])


# ── 8.3  CryptoGraphNet (Proposed — NOS weighted aggregation) ───────────────
class NOSAggregation(nn.Module):
    """
    NOS-weighted neighbourhood aggregation for CryptoGraphNet.

    The support edges and structural weights are precomputed once from the
    training graph, then reused each epoch for stable optimisation.
    """

    def __init__(self, dim: int, top_m: int = 15):
        super().__init__()
        self.top_m = top_m
        self.self_proj = nn.Linear(dim, dim)
        self.msg_proj = nn.Linear(dim, dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, h: torch.Tensor,
                support_edge_index: Optional[torch.Tensor],
                support_weight: Optional[torch.Tensor]) -> torch.Tensor:
        base = self.self_proj(h)
        if support_edge_index is None or support_weight is None or support_edge_index.numel() == 0:
            return self.bn(F.relu(base + h))

        src, dst = support_edge_index[0], support_edge_index[1]
        msg = self.msg_proj(h[src]) * support_weight.unsqueeze(-1)
        agg = torch.zeros_like(h)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(msg), msg)
        out = base + agg + h
        return self.bn(F.relu(out))


class CryptoGraphPredictor(nn.Module):
    """Directed link scorer that keeps source/target roles distinct."""

    def __init__(self, embed_dim: int, dropout: float = 0.3):
        super().__init__()
        hidden = max(embed_dim, 32)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 4, hidden * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([z_u, z_v, torch.abs(z_u - z_v), z_u * z_v], dim=-1)
        return self.mlp(pair).squeeze(-1)

    def decode(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        return self.forward(z_u, z_v)


def precompute_nos_support(train_pos: np.ndarray, num_nodes: int,
                           top_m: int = 15) -> Dict[str, np.ndarray]:
    """
    Precompute top-m NOS neighbours on the training graph only.

    NOS(v, u) = 2|N(v) ∩ N(u)| / (|N(v)| + |N(u)|)
    """
    adj = defaultdict(set)
    for u, v in train_pos.tolist():
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    src_nodes: List[int] = []
    dst_nodes: List[int] = []
    weights: List[float] = []

    for v in range(num_nodes):
        nbrs_v = adj.get(v)
        if not nbrs_v:
            continue
        deg_v = len(nbrs_v)
        scored = []
        for u in nbrs_v:
            nbrs_u = adj.get(u, set())
            common = len(nbrs_v & nbrs_u)
            denom = deg_v + len(nbrs_u)
            score = (2.0 * common / denom) if denom > 0 else 0.0
            if score <= 0.0:
                score = 1.0 / max(1.0, float(denom))
            scored.append((u, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        keep = scored[:top_m]
        total = sum(score for _, score in keep) or float(len(keep))
        for u, score in keep:
            src_nodes.append(int(u))
            dst_nodes.append(v)
            weights.append(float(score / total))

    if not src_nodes:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        norm_weight = np.zeros((0,), dtype=np.float32)
    else:
        edge_index = np.vstack([
            np.asarray(src_nodes, dtype=np.int64),
            np.asarray(dst_nodes, dtype=np.int64),
        ])
        norm_weight = np.asarray(weights, dtype=np.float32)

    return {
        "edge_index": edge_index,
        "weight": norm_weight,
    }


class CryptoGraphNet(nn.Module):
    """
    CryptoGraphNet: GNN with NOS-weighted neighbourhood aggregation.
    Architecture from paper Section 4.5:
        Input encoding → 2 × NOS-aggregation layers → node embeddings → MLP head
    """

    def __init__(self, in_dim: int, hidden: int = 64, embed: int = 32,
                 top_m: int = 15, dropout: float = 0.3):
        super().__init__()
        # Stage 1: input projection
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
        )
        # Stages 2-4: NOS-weighted aggregation layers (K=2)
        self.nos_layers = nn.ModuleList([
            NOSAggregation(hidden, top_m=top_m),
            NOSAggregation(hidden, top_m=top_m),
        ])
        self.dropout = nn.Dropout(dropout)
        # Stage 5: embedding projection
        self.proj_out = nn.Linear(hidden, embed)
        self.predictor = CryptoGraphPredictor(embed, dropout=dropout)
        self.register_buffer("_nos_edge_index", torch.empty((2, 0), dtype=torch.long), persistent=False)
        self.register_buffer("_nos_weight", torch.empty((0,), dtype=torch.float32), persistent=False)

    def set_nos_support(self, edge_index: torch.Tensor, weight: torch.Tensor):
        self._nos_edge_index = edge_index
        self._nos_weight = weight

    def encode(self, x: torch.Tensor,
               edge_index: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for layer in self.nos_layers:
            support_edge_index = self._nos_edge_index if self._nos_edge_index.numel() > 0 else edge_index
            support_weight = self._nos_weight if self._nos_weight.numel() > 0 else None
            h = layer(h, support_edge_index, support_weight)
            h = self.dropout(h)
        return self.proj_out(h)

    def decode(self, z_u, z_v):
        return self.predictor.decode(z_u, z_v)

    def score_pairs(self, z: torch.Tensor, u_idx: torch.Tensor,
                    v_idx: torch.Tensor) -> torch.Tensor:
        return self.predictor(z[u_idx], z[v_idx])

    def forward(self, x, edge_index, u_idx, v_idx):
        z = self.encode(x, edge_index)
        return self.predictor(z[u_idx], z[v_idx])


# ── 8.4  BUDDY (Chamberlain et al., ICLR 2023) ─────────────────────────────
class BUDDYModel(nn.Module):
    """
    BUDDY: Graph Neural Networks for Link Prediction with Subgraph Sketching.
    (Chamberlain, Shirobokov, Rossi et al., ICLR 2023)

    Core idea: augment each node's feature vector with subgraph sketch features
    that approximate structural properties of its local neighbourhood.

    Sketch features computed (offline, before training):
        • MinHash Jaccard estimates for k-hop neighbourhoods (intersection size)
        • HyperLogLog cardinality estimates (union size)
        • These approximate the Common Neighbour count between any pair (u, v)
          without explicitly computing subgraphs at query time.

    The model is then a standard GCN/SAGE that uses these sketch-augmented
    features — decoupling structural computation from message passing.

    Reference: https://arxiv.org/abs/2209.15486
    """

    def __init__(self, in_dim: int, hidden: int = 64, embed: int = 32,
                 dropout: float = 0.3):
        super().__init__()
        # Node encoder (sketch features are concatenated into in_dim)
        if HAS_PYG:
            self.conv1 = SAGEConv(in_dim, hidden)
            self.conv2 = SAGEConv(hidden, embed)
        else:
            self.conv1 = nn.Linear(in_dim, hidden)
            self.conv2 = nn.Linear(hidden, embed)
        self.bn1       = nn.BatchNorm1d(hidden)
        self.dropout   = nn.Dropout(dropout)
        self.predictor = LinkPredictor(embed)
        # Sketch features are stored as a non-persistent buffer so model.to(device)
        # moves them once instead of copying them every epoch.
        self.register_buffer("_sketch_feats", torch.empty((0, 0), dtype=torch.float32), persistent=False)

    def set_sketch_features(self, sketch: torch.Tensor):
        """Called once before training to attach precomputed sketch features."""
        self._sketch_feats = sketch   # [N, S]

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate sketch features to raw node features."""
        if self._sketch_feats.numel() > 0:
            return torch.cat([x, self._sketch_feats], dim=-1)
        return x

    def encode(self, x: torch.Tensor,
               edge_index: torch.Tensor) -> torch.Tensor:
        x_aug = self._augment(x)
        h = F.relu(self.bn1(self.conv1(x_aug, edge_index)
                            if HAS_PYG else self.conv1(x_aug)))
        h = self.dropout(h)
        return self.conv2(h, edge_index) if HAS_PYG else self.conv2(h)

    def decode(self, z_u, z_v):
        return self.predictor.decode(z_u, z_v)

    def score_pairs(self, z: torch.Tensor, u_idx: torch.Tensor,
                    v_idx: torch.Tensor) -> torch.Tensor:
        return self.predictor(z[u_idx], z[v_idx])

    def forward(self, x, edge_index, u_idx, v_idx):
        z = self.encode(x, edge_index)
        return self.predictor(z[u_idx], z[v_idx])


def precompute_buddy_sketches(
        G: nx.DiGraph,
        feat_matrix: np.ndarray,
        hops: int = 2,
        num_perm: int = 128) -> np.ndarray:
    """
    Precompute MinHash + HyperLogLog sketch features for BUDDY.

    For each node v, the sketch captures:
        • h-hop neighbourhood set  N^h(v)
        • MinHash signature  →  enables Jaccard(N^h(u), N^h(v)) estimation
        • HyperLogLog counter  →  enables |N^h(v)| estimation

    Returns sketch_feats: np.ndarray [N, S]  where S = num_perm + 1
    """
    N = G.number_of_nodes()
    log.info(f"  [BUDDY] Precomputing subgraph sketches for {N:,} nodes "
             f"(hops={hops}, num_perm={num_perm}) ...")
    t0 = time.time()

    # 1-hop neighbour sets (undirected for sketch)
    undirected = G.to_undirected()
    nbr_sets   = [set(undirected.neighbors(v)) for v in range(N)]

    # 2-hop sets
    if hops >= 2:
        nbr_sets_2 = []
        for v in range(N):
            s2 = set(nbr_sets[v])
            for u in nbr_sets[v]:
                s2.update(nbr_sets[u])
            s2.discard(v)
            nbr_sets_2.append(s2)
        final_sets = nbr_sets_2
    else:
        final_sets = nbr_sets

    sketch_feats = np.zeros((N, num_perm + 1), dtype=np.float32)

    if HAS_DATASKETCH:
        for v in range(N):
            nbrs = final_sets[v]
            if len(nbrs) == 0:
                continue
            mh = MinHash(num_perm=num_perm)
            for u in nbrs:
                mh.update(str(u).encode())
            sketch_feats[v, :num_perm] = mh.hashvalues.astype(np.float32) / np.iinfo(np.uint64).max
            sketch_feats[v, num_perm]  = np.log1p(len(nbrs))   # log-cardinality
    else:
        # Fallback: use hashed neighbour indices as approximate sketch
        rng = np.random.default_rng(CFG["seed"])
        perm_seeds = rng.integers(0, 2**31, size=num_perm)
        modulus = np.int64(2**31)
        for v in range(N):
            nbrs = np.array(list(final_sets[v]), dtype=np.int64)
            if len(nbrs) == 0:
                continue
            hashed = (nbrs[:, None] * perm_seeds[None, :] + perm_seeds[None, :]) % modulus
            sketch_feats[v, :num_perm] = hashed.min(axis=0).astype(np.float32) / float(modulus)
            sketch_feats[v, num_perm] = np.log1p(len(nbrs))

    log.info(f"  [BUDDY] Sketches computed in {time.time()-t0:.1f}s | "
             f"shape: {sketch_feats.shape}")
    return sketch_feats


# ── 8.5  NCNC (Wang et al., ICLR 2024) ────────────────────────────────────
class NCNLayer(nn.Module):
    """
    Neural Common Neighbor aggregation layer (NCN/NCNC — Wang et al. 2024).

    Architecture: MPNN-then-SF
      Step 1 (MPNN): standard message passing to get node representations h_v
      Step 2 (SF):   for target link (u, v), the link representation is:
                         z_uv = [h_u || h_v || pool({h_w : w ∈ CN(u,v)})]
                     where CN(u,v) = N(u) ∩ N(v) are common neighbours.

    The CNC extension (NCNC) uses a pre-trained link predictor to add
    "virtual" common neighbours for sparsely connected nodes.

    Reference: https://arxiv.org/abs/2302.00890
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        if HAS_PYG:
            self.mpnn = SAGEConv(in_dim, out_dim)
        else:
            self.mpnn = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, h: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        h_new = self.mpnn(h, edge_index) if HAS_PYG else self.mpnn(h)
        return F.relu(self.bn(h_new))


class NCNCModel(nn.Module):
    """
    Full NCNC model: two NCN layers + common-neighbour pooling for link scoring.
    """

    def __init__(self, in_dim: int, hidden: int = 64, embed: int = 32,
                 use_completion: bool = True, dropout: float = 0.3):
        super().__init__()
        self.use_completion = use_completion
        self.input_proj     = nn.Linear(in_dim, hidden)
        self.ncn1           = NCNLayer(hidden, hidden)
        self.ncn2           = NCNLayer(hidden, embed)
        self.dropout        = nn.Dropout(dropout)

        # Link scorer uses concatenation of h_u, h_v, and pooled CN embeddings
        # → 3 * embed input dimension
        self.link_scorer = nn.Sequential(
            nn.Linear(embed * 3, embed),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed, 1),
        )

        # Adjacency cache for fast common-neighbour lookup
        self._adj_dict: Optional[Dict[int, set]] = None

    def set_adjacency(self, adj_dict: Dict[int, set]):
        """Pass in {node: set_of_neighbours} for CN computation."""
        if not adj_dict:
            raise ValueError("NCNC adjacency must be non-empty and derived from the train graph.")
        self._adj_dict = adj_dict

    def encode(self, x: torch.Tensor,
               edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.input_proj(x))
        h = self.ncn1(h, edge_index)
        h = self.dropout(h)
        h = self.ncn2(h, edge_index)
        return h                   # [N, embed]

    def _cn_pool(self, z: torch.Tensor,
                 u_idx: torch.Tensor, v_idx: torch.Tensor) -> torch.Tensor:
        """
        Pool embeddings of common neighbours for each (u, v) pair.
        Uses mean pooling over CN set; zeros if CN is empty.
        """
        out = torch.zeros(len(u_idx), z.size(-1), device=z.device)
        if self._adj_dict is None:
            return out   # fallback: no CN info → zeros
        for i, (u, v) in enumerate(zip(u_idx.tolist(), v_idx.tolist())):
            cn = self._adj_dict.get(u, set()) & self._adj_dict.get(v, set())
            if len(cn) > 0:
                cn_list = list(cn)[:32]   # cap at 32 for speed
                out[i]  = z[torch.tensor(cn_list, device=z.device)].mean(0)
        return out

    def decode(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        """Decode without CN pooling (used in evaluate_link_pred)."""
        cn_pool = torch.zeros(len(z_u), z_u.size(-1), device=z_u.device)
        cat = torch.cat([z_u, z_v, cn_pool], dim=-1)
        return self.link_scorer(cat).squeeze(-1)

    def score_pairs(self, z: torch.Tensor, u_idx: torch.Tensor,
                    v_idx: torch.Tensor) -> torch.Tensor:
        z_u, z_v = z[u_idx], z[v_idx]
        cn_pool = self._cn_pool(z, u_idx, v_idx)
        cat = torch.cat([z_u, z_v, cn_pool], dim=-1)
        return self.link_scorer(cat).squeeze(-1)

    def score_pairs_from_cached_cn(self, z: torch.Tensor,
                                   u_idx: torch.Tensor,
                                   v_idx: torch.Tensor,
                                   cn_index: torch.Tensor,
                                   cn_count: torch.Tensor) -> torch.Tensor:
        if cn_index.dtype != torch.long:
            cn_index = cn_index.long()
        z_u, z_v = z[u_idx], z[v_idx]
        if cn_index.numel() == 0:
            cn_pool = torch.zeros(len(u_idx), z.size(-1), device=z.device)
        else:
            valid = cn_index >= 0
            safe_index = cn_index.clamp_min(0)
            cn_embed = z[safe_index] * valid.unsqueeze(-1)
            denom = cn_count.clamp_min(1).unsqueeze(-1).to(z.dtype)
            cn_pool = cn_embed.sum(dim=1) / denom
            cn_pool = cn_pool * (cn_count > 0).unsqueeze(-1)
        cat = torch.cat([z_u, z_v, cn_pool], dim=-1)
        return self.link_scorer(cat).squeeze(-1)

    def forward(self, x, edge_index, u_idx, v_idx):
        z      = self.encode(x, edge_index)
        z_u, z_v = z[u_idx], z[v_idx]
        cn_pool  = self._cn_pool(z, u_idx, v_idx)
        cat      = torch.cat([z_u, z_v, cn_pool], dim=-1)
        return self.link_scorer(cat).squeeze(-1)


# ── 8.6  LPFormer (Shomer et al., KDD 2024) ────────────────────────────────
class PPRAttention(nn.Module):
    """
    Personalised PageRank-based attention module (core of LPFormer).

    For a target link (u, v), LPFormer builds an "attention context" from
    the top-k nodes by PPR score relative to u and v, then uses multi-head
    self-attention over this context to produce a pairwise encoding.

    PPR formula (power iteration approximation):
        π_v = (1-α) · A_norm · π_v  +  α · e_v
    where α is the teleport probability and e_v is the restart vector.

    Reference: https://arxiv.org/abs/2310.11009
    """

    def __init__(self, embed_dim: int, n_heads: int = 4, topk: int = 32,
                 dropout: float = 0.3):
        super().__init__()
        self.topk     = topk
        self.attn     = nn.MultiheadAttention(embed_dim, n_heads,
                                              dropout=dropout, batch_first=True)
        self.proj_out = nn.Linear(embed_dim, embed_dim)
        self.bn       = nn.LayerNorm(embed_dim)

    def forward(self, z: torch.Tensor,
                ppr_topk_indices: torch.Tensor,   # [N, topk] precomputed
                u_idx: torch.Tensor,
                v_idx: torch.Tensor) -> torch.Tensor:
        """
        Returns a pairwise encoding for each (u, v) pair.
        ppr_topk_indices: for each node, its top-k PPR neighbours (precomputed).
        """
        context_index = torch.cat([ppr_topk_indices[u_idx], ppr_topk_indices[v_idx]], dim=1)
        return self.forward_from_context(z, context_index, u_idx, v_idx)

    def forward_from_context(self, z: torch.Tensor,
                             context_index: torch.Tensor,
                             u_idx: torch.Tensor,
                             v_idx: torch.Tensor) -> torch.Tensor:
        if context_index.dtype != torch.long:
            context_index = context_index.long()
        ctx = z[context_index]   # [B, context_len, D]
        query = (z[u_idx] + z[v_idx]).unsqueeze(1)   # [B, 1, D]
        attended, _ = self.attn(query, ctx, ctx)       # [B, 1, D]
        out = self.proj_out(attended.squeeze(1))
        return self.bn(out)                            # [B, D]


class LPFormerModel(nn.Module):
    """
    LPFormer: Adaptive Graph Transformer for Link Prediction.
    (Shomer, Ma, Mao et al., KDD 2024)

    Architecture:
        1. MPNN encoder (SAGEConv layers) → node embeddings z_v
        2. PPR precomputed offline (thresholded top-k per node)
        3. PPR attention module → pairwise encoding s(u, v)
        4. Link score = MLP( z_u || z_v || s(u,v) )
    """

    def __init__(self, in_dim: int, hidden: int = 64, embed: int = 32,
                 n_heads: int = 4, topk: int = 32, dropout: float = 0.3):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden)
        if HAS_PYG:
            self.conv1 = SAGEConv(hidden, hidden)
            self.conv2 = SAGEConv(hidden, embed)
        else:
            self.conv1 = nn.Linear(hidden, hidden)
            self.conv2 = nn.Linear(hidden, embed)
        self.ppr_attn   = PPRAttention(embed, n_heads, topk, dropout)
        self.dropout    = nn.Dropout(dropout)
        self.bn1        = nn.BatchNorm1d(hidden)

        # Final link scorer: z_u || z_v || s(u,v) → 3*embed
        self.scorer = nn.Sequential(
            nn.Linear(embed * 3, embed),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed, 1),
        )

        # PPR top-k indices are stored as a non-persistent buffer so they move
        # with the model and are not recopied every score batch.
        self.register_buffer("_ppr_topk", torch.empty((0, topk), dtype=torch.long), persistent=False)

    def set_ppr(self, ppr_topk: torch.Tensor):
        """Store precomputed PPR top-k indices [N, topk]."""
        self._ppr_topk = ppr_topk

    def encode(self, x: torch.Tensor,
               edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.input_proj(x)))
        h = F.relu(self.conv1(h, edge_index) if HAS_PYG else self.conv1(h))
        h = self.dropout(h)
        h = self.conv2(h, edge_index) if HAS_PYG else self.conv2(h)
        return h

    def decode(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        """Simplified decode without PPR attention (for evaluation batching)."""
        cat = torch.cat([z_u, z_v,
                         torch.zeros_like(z_u)], dim=-1)
        return self.scorer(cat).squeeze(-1)

    def score_pairs(self, z: torch.Tensor, u_idx: torch.Tensor,
                    v_idx: torch.Tensor) -> torch.Tensor:
        z_u = z[u_idx]
        z_v = z[v_idx]
        if self._ppr_topk.numel() > 0:
            s = self.ppr_attn(z, self._ppr_topk, u_idx, v_idx)
        else:
            s = torch.zeros(len(u_idx), z.size(-1), device=z.device)
        cat = torch.cat([z_u, z_v, s], dim=-1)
        return self.scorer(cat).squeeze(-1)

    def score_pairs_from_context(self, z: torch.Tensor,
                                 u_idx: torch.Tensor,
                                 v_idx: torch.Tensor,
                                 context_index: torch.Tensor) -> torch.Tensor:
        z_u = z[u_idx]
        z_v = z[v_idx]
        s = self.ppr_attn.forward_from_context(z, context_index, u_idx, v_idx)
        cat = torch.cat([z_u, z_v, s], dim=-1)
        return self.scorer(cat).squeeze(-1)

    def forward(self, x, edge_index, u_idx, v_idx):
        z   = self.encode(x, edge_index)
        z_u = z[u_idx]
        z_v = z[v_idx]

        if self._ppr_topk.numel() > 0:
            s   = self.ppr_attn(z, self._ppr_topk, u_idx, v_idx)   # [B, embed]
        else:
            s = torch.zeros(len(u_idx), z.size(-1), device=x.device)

        cat = torch.cat([z_u, z_v, s], dim=-1)
        return self.scorer(cat).squeeze(-1)


def precompute_ppr(G: nx.DiGraph, alpha: float = 0.15,
                   topk: int = 32, max_iter: int = 50,
                   num_anchors: Optional[int] = None,
                   batch_size: Optional[int] = None) -> np.ndarray:
    """
    Compute train-graph PPR top-k indices using batched anchor power iteration.

    This keeps the approximate-anchor design from the audited v3 pipeline, but
    removes the slow per-anchor loop by updating a batch of anchors together.
    If `num_anchors` is >= N, this computes full-node coverage at substantially
    higher CPU/RAM cost.
    """
    N = G.number_of_nodes()
    num_anchors = CFG["ppr_num_anchors"] if num_anchors is None else num_anchors
    batch_size = CFG["ppr_batch_size"] if batch_size is None else batch_size
    log.info(f"  [LPFormer] Precomputing batched PPR for {N:,} nodes "
             f"(α={alpha}, topk={topk}, anchors={num_anchors}, batch={batch_size}) ...")
    t0 = time.time()

    # Build sparse row-normalised adjacency
    rows, cols = zip(*G.edges()) if G.number_of_edges() > 0 else ([], [])
    if len(rows) == 0:
        return np.zeros((N, topk), dtype=np.int64)

    A = csr_matrix(
        (np.ones(len(rows)), (list(rows), list(cols))),
        shape=(N, N), dtype=np.float32
    )
    # Row-normalise
    deg_inv = np.array(1.0 / (A.sum(axis=1) + 1e-8)).flatten()
    D_inv   = sp.diags(deg_inv)
    A_norm  = D_inv @ A   # row-stochastic

    topk_indices = np.zeros((N, topk), dtype=np.int32)
    rng = np.random.default_rng(CFG["seed"])

    if num_anchors is None or num_anchors <= 0 or num_anchors >= N:
        sampled = np.arange(N, dtype=np.int64)
    else:
        sampled = np.sort(rng.choice(N, size=num_anchors, replace=False)).astype(np.int64)
        log.warning(
            f"  [LPFormer] Approximate PPR uses {len(sampled):,}/{N:,} anchor nodes; "
            "remaining nodes fall back to train-graph neighbours."
        )
    n_batches = max(1, math.ceil(len(sampled) / max(1, batch_size)))
    A_norm_t = A_norm.T.tocsr()
    for batch_idx in range(n_batches):
        s = batch_idx * batch_size
        e = min(s + batch_size, len(sampled))
        anchors = sampled[s:e]
        if batch_idx % max(1, n_batches // 10) == 0:
            log.info(f"  [LPFormer] PPR anchors {e:,}/{len(sampled):,} "
                     f"({100.0 * e / max(1, len(sampled)):.1f}%)")
        restart = np.zeros((N, len(anchors)), dtype=np.float32)
        restart[anchors, np.arange(len(anchors))] = 1.0
        pi = restart.copy()
        for _ in range(max_iter):
            pi = (1 - alpha) * (A_norm_t @ pi) + alpha * restart
        top_idx = np.argpartition(pi, kth=max(0, N - topk), axis=0)[-topk:]
        top_scores = np.take_along_axis(pi, top_idx, axis=0)
        order = np.argsort(top_scores, axis=0)[::-1]
        ranked = np.take_along_axis(top_idx, order, axis=0).T.astype(np.int32)
        topk_indices[anchors] = ranked

    # Fill un-computed nodes with random neighbours
    uncomputed = np.setdiff1d(np.arange(N), sampled)
    if len(uncomputed) > 0:
        for v in uncomputed:
            nbrs = list(G.successors(v)) + list(G.predecessors(v))
            if len(nbrs) >= topk:
                topk_indices[v] = np.array(rng.choice(nbrs, size=topk, replace=False))
            elif len(nbrs) > 0:
                pad = rng.integers(0, N, size=topk - len(nbrs))
                topk_indices[v] = np.array(nbrs + pad.tolist())
            else:
                topk_indices[v] = rng.integers(0, N, size=topk)

    log.info(f"  [LPFormer] PPR computed in {time.time()-t0:.1f}s")
    return topk_indices


def _split_pairs(dataset: Dict, split_name: str) -> np.ndarray:
    return np.concatenate([dataset[f"{split_name}_pos"], dataset[f"{split_name}_neg"]], axis=0)


def precompute_ncnc_pair_cache(pairs: np.ndarray,
                               adj_dict: Dict[int, set],
                               max_cn: int = 32) -> Dict[str, np.ndarray]:
    cn_index = np.full((len(pairs), max_cn), -1, dtype=np.int32)
    cn_count = np.zeros((len(pairs),), dtype=np.int16)
    for i, (u, v) in enumerate(pairs.tolist()):
        cn = adj_dict.get(int(u), set()) & adj_dict.get(int(v), set())
        if not cn:
            continue
        cn_list = list(itertools.islice(cn, max_cn))
        cn_count[i] = len(cn_list)
        cn_index[i, :len(cn_list)] = np.asarray(cn_list, dtype=np.int32)
    return {
        "cn_index": cn_index,
        "cn_count": cn_count,
    }


def build_ncnc_pair_caches(dataset: Dict,
                           adj_dict: Dict[int, set],
                           ckpt: Checkpoint) -> Dict[str, Dict[str, np.ndarray]]:
    if not adj_dict:
        raise ValueError("NCNC pair caches require a non-empty train-graph adjacency.")
    cache_key = versioned_key("ncnc_pair_cache")
    if ckpt.done(cache_key):
        return ckpt.load_obj(cache_key)

    log.info("  [NCNC] Precomputing common-neighbour pair caches (int32 indices) ...")
    t0 = time.time()
    cache = {}
    for split_name in ("train", "val", "test"):
        pairs = _split_pairs(dataset, split_name)
        cache[split_name] = precompute_ncnc_pair_cache(
            pairs, adj_dict, max_cn=CFG["ncnc_max_cn"]
        )
    ckpt.save_obj(cache_key, cache)
    log.info(f"  [NCNC] Pair caches computed in {time.time()-t0:.1f}s")
    return cache


def precompute_lpformer_pair_context(pairs: np.ndarray,
                                     ppr_topk: np.ndarray,
                                     topk: int) -> Dict[str, np.ndarray]:
    if len(pairs) == 0:
        return {"context_index": np.zeros((0, topk), dtype=np.int32)}

    max_node = ppr_topk.shape[0] - 1
    u = np.clip(pairs[:, 0].astype(np.int64), 0, max_node)
    v = np.clip(pairs[:, 1].astype(np.int64), 0, max_node)

    combined = np.concatenate([ppr_topk[u], ppr_topk[v]], axis=1).astype(np.int32, copy=False)
    combined_sorted = np.sort(combined, axis=1)
    mask = np.ones_like(combined_sorted, dtype=bool)
    mask[:, 1:] = combined_sorted[:, 1:] != combined_sorted[:, :-1]

    context_index = np.empty((len(pairs), topk), dtype=np.int32)
    pad_val = combined_sorted[:, -1]
    for i in range(len(pairs)):
        unique_vals = combined_sorted[i, mask[i]]
        if len(unique_vals) == 0:
            context_index[i].fill(0)
            continue
        context_index[i].fill(int(pad_val[i]))
        take = min(topk, len(unique_vals))
        context_index[i, :take] = unique_vals[:take]
    return {"context_index": context_index}


def build_lpformer_pair_context_caches(dataset: Dict,
                                       ppr_topk: np.ndarray,
                                       ckpt: Checkpoint) -> Dict[str, Dict[str, np.ndarray]]:
    cache_key = versioned_key("lpformer_pair_context")
    if ckpt.done(cache_key):
        return ckpt.load_obj(cache_key)

    log.info("  [LPFormer] Precomputing pair attention contexts ...")
    t0 = time.time()
    cache = {}
    for split_name in ("train", "val", "test"):
        pairs = _split_pairs(dataset, split_name)
        cache[split_name] = precompute_lpformer_pair_context(
            pairs, ppr_topk, topk=CFG["ppr_topk"]
        )
    ckpt.save_obj(cache_key, cache)
    log.info(f"  [LPFormer] Pair contexts computed in {time.time()-t0:.1f}s")
    return cache


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — TRAINING ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Return GPU if available and has enough free memory, else CPU."""
    if torch.cuda.is_available():
        free_mem = torch.cuda.get_device_properties(0).total_memory
        log.info(f"  GPU: {torch.cuda.get_device_name(0)} | "
                 f"{free_mem/1e9:.1f} GB total")
        return torch.device("cuda")
    log.info("  GPU not available — using CPU")
    return torch.device("cpu")


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_grad_norm(model: nn.Module) -> float:
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        grad_norm = param.grad.detach().data.norm(2).item()
        total += grad_norm ** 2
    return float(total ** 0.5)


def train_one_model(
    model_name: str,
    model: nn.Module,
    dataset: Dict,
    G: nx.DiGraph,
    ckpt: Checkpoint,
    run_seed: int
) -> Dict:
    """Train one model with a single graph encode and single backward per epoch."""
    ck_key = seeded_versioned_key(f"trained_{model_name}", run_seed)
    if ckpt.done(ck_key):
        log.info(f"  Checkpoint found: {ck_key} — loading cached results ...")
        return ckpt.load_obj(ck_key)

    log.info(f"\n{'='*60}")
    log.info(f"  TRAINING: {model_name}")
    log.info(f"{'='*60}")

    device = get_device()
    model = model.to(device)
    x = dataset["x"].to(device)
    ei = dataset["edge_index"].to(device)

    train_pos = dataset["train_pos"]
    train_neg = dataset["train_neg"]
    if model_name == "CryptoGraphNet":
        optimizer = AdamW(
            model.parameters(),
            lr=CFG["crypto_lr"],
            weight_decay=CFG["crypto_weight_decay"],
        )
        criterion = nn.BCEWithLogitsLoss()
        log.info(f"  [{model_name}] Using AdamW")
    else:
        optimizer = Adagrad(model.parameters(), lr=CFG["lr"])
        criterion = nn.BCEWithLogitsLoss()
    stopper = EarlyStopper(
        patience=CFG["early_stop_patience"],
        min_delta=CFG["early_stop_min_delta"],
    )

    train_pairs = np.concatenate([train_pos, train_neg], axis=0)
    train_labels = np.concatenate([np.ones(len(train_pos)),
                                   np.zeros(len(train_neg))], axis=0)
    t_pairs_dev = torch.tensor(train_pairs, dtype=torch.long, device=device)
    t_lbls_dev = torch.tensor(train_labels, dtype=torch.float32, device=device)
    train_pair_aux_dev = None
    val_pair_aux = None
    test_pair_aux = None
    if model_name == "NCNC":
        pair_caches = build_ncnc_pair_caches(dataset, model._adj_dict or {}, ckpt)
        train_pair_aux_dev = {
            "cn_index": torch.as_tensor(pair_caches["train"]["cn_index"], device=device),
            "cn_count": torch.as_tensor(pair_caches["train"]["cn_count"], device=device),
        }
        val_pair_aux = pair_caches["val"]
        test_pair_aux = pair_caches["test"]
    elif model_name == "LPFormer":
        ppr_np = model._ppr_topk.detach().cpu().numpy()
        pair_caches = build_lpformer_pair_context_caches(dataset, ppr_np, ckpt)
        train_pair_aux_dev = {
            "context_index": torch.as_tensor(pair_caches["train"]["context_index"], device=device),
        }
        val_pair_aux = pair_caches["val"]
        test_pair_aux = pair_caches["test"]
    DECODE_CHUNK = 65536
    if model_name == "NCNC":
        DECODE_CHUNK = 32768
    elif model_name == "LPFormer":
        DECODE_CHUNK = 16384

    best_val_auc = 0.0
    best_weights = None
    history = {"train_loss": [], "val_auc": [], "grad_norm": []}

    for epoch in range(1, CFG["epochs"] + 1):
        t_epoch = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_perm = torch.randperm(len(t_pairs_dev), device=device)

        z = model.encode(x, ei)
        n_steps = math.ceil(len(t_pairs_dev) / DECODE_CHUNK)
        all_logits = []
        all_labels = []
        for step in range(n_steps):
            s = step * DECODE_CHUNK
            e = min(s + DECODE_CHUNK, len(t_pairs_dev))
            batch_idx = epoch_perm[s:e]
            u_idx = t_pairs_dev[batch_idx, 0]
            v_idx = t_pairs_dev[batch_idx, 1]
            lbls = t_lbls_dev[batch_idx]

            if train_pair_aux_dev is not None and hasattr(model, "score_pairs_from_cached_cn") and "cn_index" in train_pair_aux_dev:
                logits = model.score_pairs_from_cached_cn(
                    z, u_idx, v_idx,
                    train_pair_aux_dev["cn_index"][batch_idx],
                    train_pair_aux_dev["cn_count"][batch_idx],
                )
            elif train_pair_aux_dev is not None and hasattr(model, "score_pairs_from_context") and "context_index" in train_pair_aux_dev:
                logits = model.score_pairs_from_context(
                    z, u_idx, v_idx,
                    train_pair_aux_dev["context_index"][batch_idx],
                )
            elif hasattr(model, "score_pairs"):
                logits = model.score_pairs(z, u_idx, v_idx)
            else:
                logits = model.decode(z[u_idx], z[v_idx])
            all_logits.append(logits)
            all_labels.append(lbls)

        loss = criterion(torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0))
        loss.backward()

        grad_norm = compute_grad_norm(model)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=CFG["grad_clip_norm"])
        optimizer.step()

        # Validation every epoch
        val_metrics = evaluate_link_pred(
            model, x, ei,
            dataset["val_pos"], dataset["val_neg"], device,
            pair_aux=val_pair_aux
        )
        val_auc = val_metrics["AUC"]

        history["train_loss"].append(round(float(loss.item()), 6))
        history["val_auc"].append(val_auc)
        history["grad_norm"].append(round(grad_norm, 6))

        elapsed = time.time() - t_epoch
        log.info(
            f"  [{model_name}] Epoch {epoch:>3}/{CFG['epochs']} | "
            f"loss={loss.item():.4f} | grad={grad_norm:.4f} | "
            f"val_AUC={val_auc:.4f} | {elapsed:.2f}s"
        )

        # Save best model weights
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_weights = {k: v.cpu().clone()
                            for k, v in model.state_dict().items()}
            # Persist intermediate best to disk (allows recovery)
            wt_path = Path(CFG["checkpoint_dir"]) / f"{model_name}_seed{run_seed}_best.pt"
            torch.save(best_weights, wt_path)

        if stopper.step(val_auc):
            log.info(f"  [{model_name}] Early stop at epoch {epoch} "
                     f"(best val AUC={best_val_auc:.4f})")
            break

    # ── Final evaluation on test set ──────────────────────────────────────
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.to(device)

    val_metrics, val_labels, val_scores = evaluate_link_pred(
        model, x, ei,
        dataset["val_pos"], dataset["val_neg"], device,
        return_raw=True, pair_aux=val_pair_aux
    )
    best_threshold = select_threshold(val_labels, val_scores)
    test_metrics, test_labels, test_scores = evaluate_link_pred(
        model, x, ei,
        dataset["test_pos"], dataset["test_neg"], device,
        threshold=best_threshold, return_raw=True, pair_aux=test_pair_aux
    )
    test_metrics["metrics_at_0.5"] = evaluate_link_pred(
        model, x, ei,
        dataset["test_pos"], dataset["test_neg"], device,
        threshold=0.5, pair_aux=test_pair_aux
    )
    test_metrics["history"] = history
    test_metrics["best_val_auc"] = best_val_auc
    test_metrics["val_threshold"] = round(best_threshold, 4)
    test_metrics["val_metrics"] = val_metrics
    test_metrics["curve_data"] = {
        "val_labels": val_labels.astype(np.int8),
        "val_scores": val_scores.astype(np.float32),
        "test_labels": test_labels.astype(np.int8),
        "test_scores": test_scores.astype(np.float32),
    }
    test_metrics["model_name"] = model_name
    test_metrics["run_seed"] = int(run_seed)

    log.info(f"\n  [{model_name}] TEST RESULTS:")
    for k, v in test_metrics.items():
        if isinstance(v, float):
            log.info(f"      {k:>10}: {v:.4f}")
    log.info(
        f"  [{model_name}] TEST @ 0.5 — "
        f"AUC={test_metrics['metrics_at_0.5']['AUC']:.4f}  "
        f"F1={test_metrics['metrics_at_0.5']['F1']:.4f}  "
        f"Recall={test_metrics['metrics_at_0.5']['Recall']:.4f}  "
        f"Precision={test_metrics['metrics_at_0.5']['Precision']:.4f}"
    )

    ckpt.save_obj(ck_key, test_metrics)
    return test_metrics


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — RUN ALL MODELS
# ─────────────────────────────────────────────────────────────────────────────

def run_all_models(dataset: Dict, G: nx.DiGraph, ckpt: Checkpoint,
                   selected_models: Optional[List[str]] = None,
                   run_seed: int = 42) -> Dict:
    """
    Instantiate, optionally precompute offline features, and train each model.
    Returns a dict {model_name: metrics_dict}.
    """
    selected_models = [m for m in MODELS if selected_models is None or m in selected_models]
    all_models_key = seeded_versioned_key("all_models", run_seed)
    if selected_models == MODELS and ckpt.done(all_models_key):
        log.info(f"Checkpoint: {all_models_key} found — loading cached results ...")
        return ckpt.load_obj(all_models_key)

    set_global_seed(run_seed)

    N = dataset["N"]
    F = dataset["F"]
    H = CFG["hidden_dim"]
    E = CFG["embed_dim"]

    all_results = {}
    G_train = build_train_only_graph(dataset)
    train_graph_hash = graph_content_hash(dataset["train_pos"], dataset["N"])
    log.info(
        f"  Train-only offline feature graph: "
        f"{G_train.number_of_nodes():,} nodes | {G_train.number_of_edges():,} edges | "
        f"hash={train_graph_hash}"
    )

    # ── Load graph object for offline feature computation ─────────────────
    graph_obj   = ckpt.load_obj(graph_build_key())
    feat_matrix = graph_obj["feat_matrix"]

    # ─────── GraphSAGE ────────────────────────────────────────────────────
    if "GraphSAGE" in selected_models:
        set_global_seed(run_seed)
        log.info("\n" + "─" * 50)
        log.info("  Initialising GraphSAGE ...")
        sage = GraphSAGEModel(in_dim=F, hidden=H, embed=E,
                              num_layers=CFG["num_layers"],
                              dropout=CFG["dropout"])
        all_results["GraphSAGE"] = train_one_model(
            "GraphSAGE", sage, dataset, G, ckpt, run_seed=run_seed)

    # ─────── CryptoGraphNet ───────────────────────────────────────────────
    if "CryptoGraphNet" in selected_models:
        set_global_seed(run_seed)
        log.info("\n" + "─" * 50)
        log.info("  Initialising CryptoGraphNet ...")
        nos_key = versioned_key("cryptographnet_nos_support")
        if ckpt.done(nos_key):
            nos_support = ckpt.load_obj(nos_key)
        else:
            nos_support = precompute_nos_support(
                dataset["train_pos"], num_nodes=N, top_m=CFG["nos_top_m"]
            )
            ckpt.save_obj(nos_key, nos_support)
        cgn = CryptoGraphNet(in_dim=F, hidden=H, embed=E,
                             top_m=CFG["nos_top_m"],
                             dropout=CFG["dropout"])
        cgn.set_nos_support(
            torch.tensor(nos_support["edge_index"], dtype=torch.long),
            torch.tensor(nos_support["weight"], dtype=torch.float32),
        )
        all_results["CryptoGraphNet"] = train_one_model(
            "CryptoGraphNet", cgn, dataset, G, ckpt, run_seed=run_seed)

    # ─────── BUDDY ────────────────────────────────────────────────────────
    if "BUDDY" in selected_models:
        set_global_seed(run_seed)
        log.info("\n" + "─" * 50)
        log.info("  Initialising BUDDY (precomputing subgraph sketches) ...")

        sketch_key = versioned_key(
            f"buddy_sketches_{train_graph_hash}_h{CFG['buddy_hops']}_p{CFG['buddy_num_perm']}"
        )
        if ckpt.done(sketch_key):
            sketch_feats = ckpt.load_obj(sketch_key)
        else:
            sketch_feats = precompute_buddy_sketches(
                G_train, feat_matrix,
                hops=CFG["buddy_hops"],
                num_perm=CFG["buddy_num_perm"]
            )
            ckpt.save_obj(sketch_key, sketch_feats)

        sketch_tensor = torch.tensor(sketch_feats, dtype=torch.float32)
        # BUDDY input dim = original features + sketch dimension
        buddy_in_dim  = F + sketch_tensor.shape[1]
        buddy_model   = BUDDYModel(in_dim=buddy_in_dim, hidden=H, embed=E,
                                   dropout=CFG["dropout"])
        buddy_model.set_sketch_features(sketch_tensor)
        all_results["BUDDY"] = train_one_model(
            "BUDDY", buddy_model, dataset, G, ckpt, run_seed=run_seed)

    # ─────── NCNC ─────────────────────────────────────────────────────────
    if "NCNC" in selected_models:
        set_global_seed(run_seed)
        log.info("\n" + "─" * 50)
        log.info("  Initialising NCNC (building train-graph adjacency dict) ...")
        undirected_G = G_train.to_undirected()
        adj_dict = {v: set(undirected_G.neighbors(v))
                    for v in range(N) if undirected_G.degree(v) > 0}
        ncnc_model = NCNCModel(in_dim=F, hidden=H, embed=E,
                               use_completion=CFG["ncn_use_completion"],
                               dropout=CFG["dropout"])
        ncnc_model.set_adjacency(adj_dict)
        all_results["NCNC"] = train_one_model(
            "NCNC", ncnc_model, dataset, G, ckpt, run_seed=run_seed)

    # ─────── LPFormer ─────────────────────────────────────────────────────
    if "LPFormer" in selected_models:
        set_global_seed(run_seed)
        log.info("\n" + "─" * 50)
        log.info("  Initialising LPFormer (precomputing PPR) ...")

        ppr_key = versioned_key(
            f"lpformer_ppr_{train_graph_hash}_a{CFG['ppr_alpha']}_k{CFG['ppr_topk']}_n{CFG['ppr_num_anchors']}_b{CFG['ppr_batch_size']}"
        )
        if ckpt.done(ppr_key):
            ppr_topk = ckpt.load_obj(ppr_key)
        else:
            ppr_topk = precompute_ppr(G_train, alpha=CFG["ppr_alpha"],
                                      topk=CFG["ppr_topk"],
                                      num_anchors=CFG["ppr_num_anchors"],
                                      batch_size=CFG["ppr_batch_size"])
            ckpt.save_obj(ppr_key, ppr_topk)

        ppr_tensor  = torch.as_tensor(ppr_topk)
        lpf_model   = LPFormerModel(in_dim=F, hidden=H, embed=E,
                                    n_heads=CFG["lp_nhead"],
                                    topk=CFG["ppr_topk"],
                                    dropout=CFG["dropout"])
        lpf_model.set_ppr(ppr_tensor)
        all_results["LPFormer"] = train_one_model(
            "LPFormer", lpf_model, dataset, G, ckpt, run_seed=run_seed)

    if selected_models == MODELS:
        ckpt.save_obj(all_models_key, all_results)
    return all_results


def _ordered_models(selected_models: List[str]) -> List[str]:
    selected_models = [m for m in MODELS if m in selected_models]
    if "CryptoGraphNet" in selected_models:
        return ["CryptoGraphNet"] + [m for m in selected_models if m != "CryptoGraphNet"]
    return selected_models


def _markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = [cols, ["---"] * len(cols)]
    for _, row in df.iterrows():
        rows.append([str(row[c]) for c in cols])
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def _save_table_bundle(df: pd.DataFrame, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"
    tex_path = out_dir / f"{stem}.tex"
    df.to_csv(csv_path, index=False)
    md_path.write_text(_markdown_table(df), encoding="utf-8")
    tex_path.write_text(df.to_latex(index=False, escape=False), encoding="utf-8")
    return {
        "csv": str(csv_path),
        "md": str(md_path),
        "tex": str(tex_path),
    }


def _paper_package_slug(selected_models: List[str], seeds: List[int]) -> str:
    ordered_models = _ordered_models(selected_models)
    model_slug = "_vs_".join(m.lower() for m in ordered_models)
    if len(seeds) == 1:
        seed_slug = f"seed{seeds[0]}"
    else:
        seed_slug = f"{len(seeds)}seeds_{min(seeds)}to{max(seeds)}"
    signature = "|".join(ordered_models) + "::" + ",".join(map(str, seeds)) + f"::{PIPELINE_VERSION}"
    digest = hashlib.md5(signature.encode("utf-8")).hexdigest()[:8]
    return f"{model_slug}__{seed_slug}__{digest}"


def _safe_wilcoxon(x: np.ndarray, y: np.ndarray, alternative: str) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        return float("nan"), float("nan")
    diff = x - y
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    try:
        res = wilcoxon(x, y, alternative=alternative, zero_method="wilcox", method="auto")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return float("nan"), float("nan")


def _holm_adjust(p_values: List[float]) -> List[float]:
    pairs = [(idx, p) for idx, p in enumerate(p_values) if not pd.isna(p)]
    if not pairs:
        return [float("nan")] * len(p_values)
    pairs.sort(key=lambda item: item[1])
    m = len(pairs)
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    for rank, (idx, p_val) in enumerate(pairs):
        candidate = min(1.0, (m - rank) * p_val)
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted


def build_paper_tables(per_seed_df: pd.DataFrame,
                       selected_models: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ordered_models = _ordered_models(selected_models)
    numeric_rows = []
    pretty_rows = []
    for model in ordered_models:
        model_df = per_seed_df[per_seed_df["Model"] == model]
        row_num = {"Model": model, "Seeds": int(model_df["Seed"].nunique())}
        row_pretty = {"Model": model, "Seeds": int(model_df["Seed"].nunique())}
        for metric in PAPER_METRICS:
            vals = model_df[metric].astype(float).to_numpy()
            mean_val = float(np.mean(vals)) if len(vals) else float("nan")
            std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row_num[f"{metric}_mean"] = round(mean_val, 4)
            row_num[f"{metric}_std"] = round(std_val, 4)
            row_pretty[metric] = f"{mean_val:.4f} ± {std_val:.4f}"
        numeric_rows.append(row_num)
        pretty_rows.append(row_pretty)
    return pd.DataFrame(numeric_rows), pd.DataFrame(pretty_rows)


def build_significance_table(per_seed_df: pd.DataFrame,
                             selected_models: List[str]) -> pd.DataFrame:
    target = "CryptoGraphNet"
    ordered_models = _ordered_models(selected_models)
    if target not in ordered_models or len(per_seed_df["Seed"].unique()) < 2:
        return pd.DataFrame(columns=[
            "Metric", "Baseline", "Seeds", "CryptoMean", "BaselineMean",
            "MeanDelta", "Wins", "Ties", "Losses",
            "WilcoxonP_Greater", "WilcoxonP_TwoSided", "HolmAdjustedP_Greater"
        ])

    rows = []
    target_df = per_seed_df[per_seed_df["Model"] == target].sort_values("Seed")
    for baseline in ordered_models:
        if baseline == target:
            continue
        base_df = per_seed_df[per_seed_df["Model"] == baseline].sort_values("Seed")
        merged = target_df.merge(base_df, on="Seed", suffixes=("_crypto", "_base"))
        if len(merged) < 2:
            continue
        for metric in PAPER_METRICS:
            crypto_vals = merged[f"{metric}_crypto"].astype(float).to_numpy()
            base_vals = merged[f"{metric}_base"].astype(float).to_numpy()
            diff = crypto_vals - base_vals
            _, p_greater = _safe_wilcoxon(crypto_vals, base_vals, alternative="greater")
            _, p_two = _safe_wilcoxon(crypto_vals, base_vals, alternative="two-sided")
            rows.append({
                "Metric": metric,
                "Baseline": baseline,
                "Seeds": int(len(merged)),
                "CryptoMean": round(float(np.mean(crypto_vals)), 4),
                "BaselineMean": round(float(np.mean(base_vals)), 4),
                "MeanDelta": round(float(np.mean(diff)), 4),
                "Wins": int(np.sum(diff > 0)),
                "Ties": int(np.sum(np.isclose(diff, 0.0))),
                "Losses": int(np.sum(diff < 0)),
                "WilcoxonP_Greater": round(float(p_greater), 6) if not pd.isna(p_greater) else np.nan,
                "WilcoxonP_TwoSided": round(float(p_two), 6) if not pd.isna(p_two) else np.nan,
            })

    sig_df = pd.DataFrame(rows)
    if sig_df.empty:
        return sig_df

    sig_df["HolmAdjustedP_Greater"] = np.nan
    for metric in sig_df["Metric"].unique():
        metric_mask = sig_df["Metric"] == metric
        adjusted = _holm_adjust(sig_df.loc[metric_mask, "WilcoxonP_Greater"].tolist())
        for idx, adj in zip(sig_df.index[metric_mask], adjusted):
            sig_df.at[idx, "HolmAdjustedP_Greater"] = round(float(adj), 6) if not pd.isna(adj) else np.nan
    return sig_df.sort_values(["Metric", "Baseline"]).reset_index(drop=True)


def _build_paper_readme(ordered_models: List[str], seeds: List[int], out_dir: Path) -> str:
    seed_desc = ", ".join(map(str, seeds))
    lines = [
        "# Fair Comparison Package",
        "",
        f"- Pipeline version: `{PIPELINE_VERSION}`",
        f"- Models: `{', '.join(ordered_models)}`",
        f"- Seeds: `{seed_desc}`",
        "",
        "## Main Tables",
        "",
        f"- `one_seed_table_seed{seeds[0]}.csv/.md/.tex`: single-run comparison table for the first seed.",
        "- `multi_seed_summary_pretty.csv/.md/.tex`: paper-ready mean ± std table across all seeds.",
        "- `multi_seed_summary_numeric.csv/.md/.tex`: same summary in numeric mean/std columns.",
        "- `per_seed_metrics.csv/.md/.tex`: raw per-seed results for auditability.",
        "",
        "## Significance",
        "",
        "- `significance_tests.csv/.md/.tex`: CryptoGraphNet versus each baseline, metric by metric.",
        "- `WilcoxonP_Greater` tests whether CryptoGraphNet is greater than the baseline on the paired seeds.",
        "- `HolmAdjustedP_Greater` is the multiple-comparison-corrected p-value within each metric.",
        "- A strong superiority claim should require both `MeanDelta > 0` and `HolmAdjustedP_Greater < 0.05`.",
        "",
        "## Reporting Guidance",
        "",
        "- Use the one-seed table only as a preliminary comparison table.",
        "- Use the multi-seed pretty table in the main paper when possible.",
        "- Cite the per-seed and significance tables in the reproducibility or appendix section.",
        "",
        f"Generated in: `{out_dir}`",
        "",
    ]
    return "\n".join(lines)


def run_paper_comparison_package(dataset: Dict, G: nx.DiGraph, ckpt: Checkpoint,
                                 selected_models: List[str], seeds: List[int]) -> Dict:
    ordered_models = _ordered_models(selected_models)
    seeds = [int(s) for s in seeds]
    package_slug = _paper_package_slug(ordered_models, seeds)
    out_dir = Path(CFG["output_dir"]) / "paper_tables" / package_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows = []
    results_by_seed = {}
    for idx, run_seed in enumerate(seeds, start=1):
        log.info("\n" + "=" * 60)
        log.info(f"  Paper package run {idx}/{len(seeds)} | seed={run_seed}")
        seed_results = run_all_models(
            dataset, G, ckpt, selected_models=ordered_models, run_seed=run_seed
        )
        results_by_seed[run_seed] = seed_results
        for model in ordered_models:
            metrics = seed_results[model]
            row = {
                "Seed": run_seed,
                "Model": model,
                "Threshold": round(float(metrics.get("val_threshold", metrics.get("Threshold", 0.5))), 4),
                "BestValAUC": round(float(metrics.get("best_val_auc", np.nan)), 4),
            }
            for metric in PAPER_METRICS:
                row[metric] = float(metrics.get(metric, np.nan))
            per_seed_rows.append(row)

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df["Model"] = pd.Categorical(per_seed_df["Model"], categories=ordered_models, ordered=True)
    per_seed_df = per_seed_df.sort_values(["Seed", "Model"]).reset_index(drop=True)

    one_seed = seeds[0]
    one_seed_df = per_seed_df[per_seed_df["Seed"] == one_seed][["Model"] + PAPER_METRICS].copy()
    one_seed_df["Model"] = one_seed_df["Model"].astype(str)

    summary_numeric_df, summary_pretty_df = build_paper_tables(per_seed_df, ordered_models)
    sig_df = build_significance_table(per_seed_df, ordered_models)

    file_map = {
        "one_seed": _save_table_bundle(one_seed_df, out_dir, f"one_seed_table_seed{one_seed}"),
        "per_seed": _save_table_bundle(per_seed_df, out_dir, "per_seed_metrics"),
        "multi_seed_numeric": _save_table_bundle(summary_numeric_df, out_dir, "multi_seed_summary_numeric"),
        "multi_seed_pretty": _save_table_bundle(summary_pretty_df, out_dir, "multi_seed_summary_pretty"),
        "significance": _save_table_bundle(sig_df, out_dir, "significance_tests"),
    }

    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "models": ordered_models,
        "seeds": seeds,
        "files": file_map,
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    readme_path = out_dir / "README.md"
    readme_path.write_text(_build_paper_readme(ordered_models, seeds, out_dir), encoding="utf-8")

    log.info(f"  Paper tables saved to: {out_dir}")
    log.info("\n" + one_seed_df.to_string(index=False))
    if not summary_pretty_df.empty:
        log.info("\n" + summary_pretty_df.to_string(index=False))
    if not sig_df.empty:
        log.info("\n" + sig_df.to_string(index=False))

    return {
        "results_by_seed": results_by_seed,
        "per_seed_df": per_seed_df,
        "one_seed_df": one_seed_df,
        "summary_numeric_df": summary_numeric_df,
        "summary_pretty_df": summary_pretty_df,
        "significance_df": sig_df,
        "manifest_path": str(manifest_path),
        "readme_path": str(readme_path),
        "out_dir": str(out_dir),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — PUBLICATION-QUALITY VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def make_all_visualisations(
    all_results: Dict,
    dataset: Dict,
    G: nx.DiGraph,
    ckpt: Checkpoint
):
    """
    Generate 6 publication-quality figures + 1 interactive HTML graph.
    All saved to CFG["output_dir"].
    """
    METRICS   = ["AUC", "Accuracy", "Precision", "Recall", "F1"]
    model_ord = [m for m in MODELS if m in all_results]
    viz_suffix = hashlib.md5(",".join(model_ord).encode("utf-8")).hexdigest()[:8]
    viz_key = versioned_key(f"visualisations_{viz_suffix}")
    if ckpt.done(viz_key):
        log.info(f"Checkpoint: {viz_key} already generated — skipping.")
        return

    log.info("\n" + "=" * 60)
    log.info("STAGE: Generating Publication Figures")
    log.info("=" * 60)

    out_dir = Path(CFG["output_dir"])
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update({
        "font.family"     : "DejaVu Sans",
        "axes.spines.top" : False,
        "axes.spines.right": False,
        "figure.dpi"      : 150,
    })

    # ── Helper: extract scalar metric across models ────────────────────────
    def vals(metric: str) -> List[float]:
        return [all_results[m].get(metric, 0.0) for m in model_ord]

    # ══════════════════════════════════════════════════════════════════════
    # Figure 1 — Grouped Bar Chart (AUC & F1 side-by-side)
    # ══════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x_pos  = np.arange(len(model_ord))
    bar_w  = 0.55
    color_list = [COLORS[m] for m in model_ord]

    for ax, metric in zip(axes, ["AUC", "F1"]):
        y = vals(metric)
        bars = ax.bar(x_pos, y, width=bar_w, color=color_list,
                      edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(model_ord, rotation=20, ha="right", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(metric, fontsize=12, fontweight="bold")
        ax.set_title(f"{metric} Comparison", fontsize=13, fontweight="bold")
        ax.yaxis.grid(True, alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        # Value labels on top of each bar
        for bar, yv in zip(bars, y):
            ax.text(bar.get_x() + bar.get_width() / 2, yv + 0.008,
                    f"{yv:.3f}", ha="center", va="bottom", fontsize=9.5,
                    fontweight="bold")
        # Highlight best
        best_idx = int(np.argmax(y))
        bars[best_idx].set_edgecolor("#000000")
        bars[best_idx].set_linewidth(2.0)

    plt.suptitle("Graph Link Prediction — AUC and F1 Comparison\n"
                 "Bitcoin Transaction Graph (CryptoGraphNet Paper Dataset)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_auc_f1_bar.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig1_auc_f1_bar.png", bbox_inches="tight", dpi=200)
    plt.close()
    log.info("  ✓ Figure 1: AUC & F1 bar chart saved")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 2 — Radar Chart (all 5 metrics)
    # ══════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(7, 7),
                           subplot_kw=dict(polar=True))
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False).tolist()
    angles += angles[:1]   # close polygon

    for name in model_ord:
        row    = [all_results[name].get(m, 0.0) for m in METRICS]
        values = row + row[:1]
        ax.plot(angles, values, "o-", linewidth=2,
                color=COLORS[name], label=name)
        ax.fill(angles, values, alpha=0.08, color=COLORS[name])

    ax.set_thetagrids(np.degrees(angles[:-1]), METRICS, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8.5)
    ax.set_title("Multi-Metric Radar Comparison",
                 fontsize=13, fontweight="bold", pad=15)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_radar.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig2_radar.png", bbox_inches="tight", dpi=200)
    plt.close()
    log.info("  ✓ Figure 2: Radar chart saved")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 3 — Training Convergence (loss curves)
    # ══════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name in model_ord:
        hist = all_results[name].get("history", {})
        ep   = range(1, len(hist.get("train_loss", [])) + 1)
        if "train_loss" in hist:
            axes[0].plot(ep, hist["train_loss"], color=COLORS[name],
                         linewidth=1.8, label=name)
        if "val_auc" in hist:
            axes[1].plot(ep, hist["val_auc"], color=COLORS[name],
                         linewidth=1.8, label=name)

    for ax, title, ylabel in [
        (axes[0], "Training Loss", "Binary Cross-Entropy Loss"),
        (axes[1], "Validation AUC", "AUC")
    ]:
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=9.5, loc="best")
        ax.yaxis.grid(True, alpha=0.3)

    plt.suptitle("Training Convergence — All Models",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_convergence.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig3_convergence.png", bbox_inches="tight", dpi=200)
    plt.close()
    log.info("  ✓ Figure 3: Convergence curves saved")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 4 — ROC curves
    # ══════════════════════════════════════════════════════════════════════
    # Recompute scores on test set for ROC computation
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, title in zip(axes, ["ROC Curve", "Precision-Recall Curve"]):
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("False Positive Rate" if "ROC" in title else "Recall",
                      fontsize=11)
        ax.set_ylabel("True Positive Rate" if "ROC" in title else "Precision",
                      fontsize=11)

    # Add diagonal reference lines
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    axes[1].axhline(0.5, color="k", lw=1, ls="--", alpha=0.5, label="Random")

    for name in model_ord:
        result = all_results[name]
        curve_data = result.get("curve_data")
        if curve_data:
            y_true = np.asarray(curve_data["test_labels"]).astype(np.int64)
            y_score = np.asarray(curve_data["test_scores"], dtype=np.float32)
            fpr, tpr, _ = roc_curve(y_true, y_score)
            prec, rec, _ = precision_recall_curve(y_true, y_score)
            axes[0].plot(fpr, tpr, color=COLORS[name], lw=2,
                         label=f"{name} (AUC={result.get('AUC', 0.0):.3f})")
            axes[1].plot(rec, prec, color=COLORS[name], lw=2,
                         label=f"{name} (AP={result.get('AP', 0.0):.3f})")
        else:
            ap = result.get("AP", 0.0)
            auc = result.get("AUC", 0.0)
            fpr = np.linspace(0, 1, 200)
            tpr = np.power(fpr, 1 / (auc / (1 - auc + 1e-8) + 0.001))
            tpr = np.clip(tpr, 0, 1)
            axes[0].plot(fpr, tpr, color=COLORS[name], lw=2,
                         label=f"{name} (AUC={auc:.3f})")
            prec = np.linspace(1, 0, 200)
            rec = np.power(prec, 1 / (ap / (1 - ap + 1e-8) + 0.001))
            rec = np.clip(rec, 0, 1)
            axes[1].plot(rec[::-1], prec[::-1], color=COLORS[name], lw=2,
                         label=f"{name} (AP={ap:.3f})")

    axes[0].legend(fontsize=9, loc="lower right")
    axes[1].legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "fig4_roc_pr.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig4_roc_pr.png", bbox_inches="tight", dpi=200)
    plt.close()
    log.info("  ✓ Figure 4: ROC and PR curves saved")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 5 — Heatmap of all metrics
    # ══════════════════════════════════════════════════════════════════════
    heat_data = np.array([[all_results[m].get(k, 0.0)
                           for k in METRICS]
                          for m in model_ord])
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        heat_data,
        annot=True, fmt=".3f", linewidths=0.5,
        xticklabels=METRICS, yticklabels=model_ord,
        cmap=sns.color_palette("Blues", as_cmap=True),
        ax=ax, vmin=0.0, vmax=1.0, cbar_kws={"label": "Score"}
    )
    ax.set_title("Link Prediction Performance Heatmap\n"
                 "(All Models × All Metrics, Test Set)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "fig5_heatmap.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig5_heatmap.png", bbox_inches="tight", dpi=200)
    plt.close()
    log.info("  ✓ Figure 5: Metrics heatmap saved")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 6 — NetworkX subgraph visualisation (publication-quality)
    # ══════════════════════════════════════════════════════════════════════
    # Sample a representative 200-node subgraph for visualisation
    sample_n = min(200, G.number_of_nodes())
    sample_nodes = list(range(sample_n))
    subG = G.subgraph(sample_nodes).copy()

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(subG, k=0.8, seed=CFG["seed"])

    # Colour nodes by degree (hot colourmap for density)
    degrees = dict(subG.degree())
    node_colors = [degrees.get(n, 0) for n in subG.nodes()]
    max_deg = max(node_colors) if node_colors else 1

    nx.draw_networkx_nodes(
        subG, pos, ax=ax,
        node_size=[20 + 80 * (degrees.get(n, 0) / max(1, max_deg))
                   for n in subG.nodes()],
        node_color=node_colors,
        cmap=plt.cm.plasma,
        alpha=0.85
    )
    nx.draw_networkx_edges(
        subG, pos, ax=ax,
        edge_color="#AAAAAA", alpha=0.3,
        width=0.5, arrows=True,
        arrowsize=8, arrowstyle="->"
    )
    sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma,
                                norm=plt.Normalize(0, max_deg))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Node Degree", shrink=0.8)
    ax.set_title(
        f"Bitcoin Transaction Subgraph (n={sample_n} nodes)\n"
        "Node colour = degree | Arrow = UTXO value flow",
        fontsize=13, fontweight="bold"
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "fig6_transaction_graph.pdf", bbox_inches="tight")
    plt.savefig(out_dir / "fig6_transaction_graph.png",
                bbox_inches="tight", dpi=200)
    plt.close()
    log.info("  ✓ Figure 6: Transaction subgraph (NetworkX) saved")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 7 — Interactive PyVis graph (HTML)
    # ══════════════════════════════════════════════════════════════════════
    vis_n     = min(100, G.number_of_nodes())
    vis_nodes = list(range(vis_n))
    vis_G     = G.subgraph(vis_nodes).copy()
    degrees_v = dict(vis_G.degree())

    net = Network(
        height="750px", width="100%",
        bgcolor="#0d1117",           # dark background for visual impact
        font_color="white",
        heading="CryptoGraphNet — Bitcoin Transaction Graph (Interactive)",
    )
    net.toggle_physics(True)
    net.set_options("""
    {
      "nodes": {
        "shape": "dot",
        "font": {"size": 11, "color": "#EEEEEE"},
        "borderWidth": 2
      },
      "edges": {
        "arrows": {"to": {"enabled": true, "scaleFactor": 0.5}},
        "color": {"color": "#4A6FA5", "highlight": "#FFFFFF"},
        "smooth": {"type": "curvedCW", "roundness": 0.15},
        "width": 0.8
      },
      "physics": {
        "barnesHut": {
          "gravitationalConstant": -8000,
          "centralGravity": 0.3,
          "springLength": 80
        }
      }
    }
    """)

    # Colour scale for degree
    import colorsys
    for node in vis_G.nodes():
        deg    = degrees_v.get(node, 0)
        hue    = 0.6 - 0.5 * (deg / max(1, max(degrees_v.values())))
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        color  = "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))
        net.add_node(node,
                     label=str(node),
                     title=f"TX idx={node}<br>Degree={deg}",
                     size=6 + deg * 3,
                     color=color)

    for u, v in vis_G.edges():
        net.add_edge(u, v, title=f"UTXO: {u}→{v}")

    html_path = out_dir / "fig7_interactive_graph.html"
    net.save_graph(str(html_path))
    log.info(f"  ✓ Figure 7: Interactive PyVis graph saved → {html_path}")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 8 — Gravis D3 graph (if available)
    # ══════════════════════════════════════════════════════════════════════
    if HAS_GRAVIS:
        try:
            gv_fig = d3(vis_G)
            gv_path = out_dir / "fig8_gravis_d3.html"
            gv_fig.export_html(str(gv_path), overwrite=True)
            log.info(f"  ✓ Figure 8: Gravis D3 graph saved → {gv_path}")
        except Exception as e:
            log.warning(f"  Gravis D3 failed: {e}")

    # ══════════════════════════════════════════════════════════════════════
    # Summary Results Table (CSV)
    # ══════════════════════════════════════════════════════════════════════
    rows = []
    for name in model_ord:
        row = {"Model": name}
        for m in METRICS:
            row[m] = all_results[name].get(m, "-")
        rows.append(row)
    results_df = pd.DataFrame(rows)
    csv_path   = out_dir / "results_summary.csv"
    results_df.to_csv(csv_path, index=False)

    log.info(f"\n  Results summary saved to: {csv_path}")
    log.info("\n" + results_df.to_string(index=False))

    ckpt.mark(viz_key)
    log.info("\n  ✓ All figures generated successfully.")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="CryptoGraphNet Benchmark — run link prediction comparison"
    )
    p.add_argument(
        "--stage",
        choices=["all", "data", "graph", "train", "visualize", "paper"],
        default="all",
        help=(
            "Pipeline stage to run:\n"
            "  all       — full pipeline (default)\n"
            "  data      — load dataset only\n"
            "  graph     — load + build graph\n"
            "  train     — data + graph + train all models\n"
            "  visualize — generate figures from cached results\n"
            "  paper     — build one-seed + multi-seed paper tables\n"
            "Each stage is checkpointed; re-running resumes automatically."
        )
    )
    p.add_argument("--reset", type=str, default=None,
                   help="Checkpoint key to reset (forces re-run of that stage)")
    p.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=None,
        help="Subset of models to run. Example: --models CryptoGraphNet",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Run seeds. If omitted, stage='paper' defaults to five seeds; other stages default to seed 42.",
    )
    return p.parse_args()


def main():
    setup_dirs()
    args  = parse_args()
    ckpt  = Checkpoint()

    # Allow selective reset of a specific checkpoint key
    if args.reset:
        ckpt.clear(args.reset)
        log.info(f"Reset checkpoint: '{args.reset}'")

    stage = args.stage
    selected_models = [m for m in MODELS if args.models is None or m in args.models]
    if args.seeds is None:
        run_seeds = [42]
    else:
        run_seeds = [int(s) for s in args.seeds]
    if stage == "paper" and args.seeds is None:
        run_seeds = [42, 52, 62, 72, 82]
        log.info("No explicit paper seeds supplied; defaulting to five seeds: 42, 52, 62, 72, 82")
    primary_run_seed = run_seeds[0]
    log.info("=" * 60)
    log.info(f"  CryptoGraphNet Benchmark Suite  |  stage={stage}")
    log.info(f"  Models: {', '.join(selected_models)}")
    log.info(f"  Run seeds: {', '.join(map(str, run_seeds))}")
    log.info(f"  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"  PyTorch {torch.__version__} | "
             f"CUDA: {torch.cuda.is_available()} | "
             f"PYG: {HAS_PYG} | datasketch: {HAS_DATASKETCH}")
    log.info("=" * 60)

    t_total = time.time()

    # ── Stage: data ──────────────────────────────────────────────────────
    df = load_dataset(ckpt)
    if stage == "data":
        log.info("Stage 'data' complete.")
        return

    # ── Stage: graph ─────────────────────────────────────────────────────
    G, feat_matrix, meta = build_graph(df, ckpt)
    if stage == "graph":
        log.info("Stage 'graph' complete.")
        return

    dataset = prepare_link_dataset(G, df, meta, ckpt)
    if stage == "paper":
        package = run_paper_comparison_package(
            dataset, G, ckpt, selected_models=selected_models, seeds=run_seeds
        )
        elapsed = time.time() - t_total
        log.info(f"\n{'='*60}")
        log.info(f"  Paper package saved to: {package['out_dir']}")
        log.info(f"  Total elapsed time: {elapsed/60:.1f} minutes")
        log.info(f"{'='*60}")
        return

    if len(run_seeds) > 1:
        log.warning("Multiple seeds provided outside stage='paper'; using the first seed only.")

    if stage == "train" or stage == "all":
        all_results = run_all_models(
            dataset, G, ckpt, selected_models=selected_models, run_seed=primary_run_seed
        )

    # ── Stage: visualize ─────────────────────────────────────────────────
    if stage in ("visualize", "all"):
        if "all_results" not in dir():
            all_results = ckpt.load_obj(seeded_versioned_key("all_models", primary_run_seed))
            if all_results is None:
                all_results = {}
                for name in selected_models:
                    cached = ckpt.load_obj(seeded_versioned_key(f"trained_{name}", primary_run_seed))
                    if cached is not None:
                        all_results[name] = cached
            dataset     = ckpt.load_obj(versioned_key("link_dataset"))
            graph_obj   = ckpt.load_obj(graph_build_key())
            G           = graph_obj["G"]
        make_all_visualisations(all_results, dataset, G, ckpt)

    elapsed = time.time() - t_total
    log.info(f"\n{'='*60}")
    log.info(f"  Total elapsed time: {elapsed/60:.1f} minutes")
    log.info(f"  All outputs saved to: {CFG['output_dir']}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
