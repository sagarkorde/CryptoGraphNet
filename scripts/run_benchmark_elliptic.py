"""
=============================================================================
  Elliptic Public-Dataset Benchmark Runner
=============================================================================
  Purpose:
    Run the existing CryptoGraphNet benchmark stack on the public Elliptic
    Bitcoin dataset without touching any checkpoints, outputs, or code paths
    used for the custom dataset.

  Key guarantees:
    - Separate script
    - Separate checkpoint directory
    - Separate output directory
    - Dedicated Elliptic CSV loader / graph builder
=============================================================================
"""

from __future__ import annotations

import argparse
import hashlib
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
SHARED_SCRIPT_PATH = SCRIPT_DIR / "run_benchmark.py"
DEFAULT_DATASET_DIR = ROOT_DIR / "datasets" / "elliptic"
ELLIPTIC_RUN_NAMESPACE = "elliptic_public_v1"
MODEL_CHOICES = ["GraphSAGE", "CryptoGraphNet", "BUDDY", "NCNC", "LPFormer"]


def _load_shared_benchmark_module(shared_script_path: Path):
    if not shared_script_path.exists():
        raise FileNotFoundError(f"Shared benchmark script not found: {shared_script_path}")

    source = shared_script_path.read_text(encoding="utf-8")
    marker = "setup_dirs()\nlog = get_logger()\n"
    if marker not in source:
        raise RuntimeError("Unable to load shared benchmark safely: logger bootstrap marker not found.")
    source = source.replace(
        marker,
        "log = logging.getLogger('elliptic_benchmark_deferred')\n",
        1,
    )

    module = types.ModuleType("elliptic_shared_benchmark")
    module.__file__ = str(shared_script_path)
    module.__dict__["__name__"] = "elliptic_shared_benchmark"
    exec(compile(source, str(shared_script_path), "exec"), module.__dict__)
    return module


def _dataset_tag(dataset_dir: Path) -> str:
    raw = str(dataset_dir.resolve()).encode("utf-8")
    return f"{dataset_dir.name}_{hashlib.md5(raw).hexdigest()[:8]}"


def _configure_shared_runtime(shared, dataset_dir: Path) -> str:
    dataset_tag = _dataset_tag(dataset_dir)
    shared.CFG["dataset_path"] = str(dataset_dir)
    shared.CFG["output_dir"] = str(ROOT_DIR / "benchmark_results_elliptic" / dataset_tag)
    shared.CFG["checkpoint_dir"] = str(ROOT_DIR / "benchmark_checkpoints_elliptic" / dataset_tag)
    shared.setup_dirs()
    shared.log = shared.get_logger(f"elliptic_benchmark_{dataset_tag}")
    return dataset_tag


def _elliptic_paths(dataset_dir: Path) -> Tuple[Path, Path, Path]:
    classes_path = dataset_dir / "elliptic_txs_classes.csv"
    edges_path = dataset_dir / "elliptic_txs_edgelist.csv"
    features_path = dataset_dir / "elliptic_txs_features.csv"
    missing = [p for p in (classes_path, edges_path, features_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Elliptic dataset is incomplete. Missing: " + ", ".join(str(p) for p in missing)
        )
    return classes_path, edges_path, features_path


def load_elliptic_dataset(shared, ckpt, dataset_dir: Path,
                          max_nodes: Optional[int] = None) -> pd.DataFrame:
    cache_key = "data_load"
    if ckpt.done(cache_key):
        shared.log.info("Checkpoint found: data_load — loading cached Elliptic DataFrame ...")
        return ckpt.load_obj(cache_key)

    classes_path, _, features_path = _elliptic_paths(dataset_dir)
    shared.log.info("=" * 60)
    shared.log.info("STAGE: Elliptic Public Dataset Loading")
    shared.log.info("=" * 60)

    features = pd.read_csv(features_path, header=None)
    feature_cols = ["txId", "time_step"] + [f"feat_{i}" for i in range(features.shape[1] - 2)]
    features.columns = feature_cols

    classes = pd.read_csv(classes_path)
    df = features.merge(classes, on="txId", how="left", validate="one_to_one")
    df["class"] = df["class"].fillna("unknown").astype(str)
    df = df.sort_values(["time_step", "txId"]).reset_index(drop=True)

    if max_nodes is not None and len(df) > max_nodes:
        shared.log.warning(
            f"Truncating Elliptic dataset from {len(df):,} to {max_nodes:,} nodes for this run."
        )
        df = df.iloc[:max_nodes].copy().reset_index(drop=True)

    data_feature_cols = [c for c in df.columns if c.startswith("feat_")]
    df[data_feature_cols] = df[data_feature_cols].astype(np.float32)
    df["txId"] = df["txId"].astype(np.int64)
    df["time_step"] = df["time_step"].astype(np.int32)

    shared.log.info(
        f"  Loaded Elliptic dataset: {len(df):,} rows | "
        f"{len(data_feature_cols)} features | "
        f"time steps={df['time_step'].nunique():,}"
    )
    ckpt.save_obj(cache_key, df)
    return df


def build_elliptic_graph(shared, df: pd.DataFrame, ckpt, dataset_dir: Path) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    cache_key = "graph_build"
    if ckpt.done(cache_key):
        shared.log.info("Checkpoint found: graph_build — loading cached Elliptic graph ...")
        obj = ckpt.load_obj(cache_key)
        return obj["G"], obj["feat_matrix"], obj["meta"]

    _, edges_path, _ = _elliptic_paths(dataset_dir)
    shared.log.info("=" * 60)
    shared.log.info("STAGE: Elliptic Graph Construction")
    shared.log.info("=" * 60)

    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    feat_matrix = df[feature_cols].to_numpy(dtype=np.float32, copy=True)

    tx_to_idx = {int(tx): idx for idx, tx in enumerate(df["txId"].tolist())}
    edges_df = pd.read_csv(edges_path)
    src = edges_df["txId1"].map(tx_to_idx)
    dst = edges_df["txId2"].map(tx_to_idx)
    valid = src.notna() & dst.notna()
    edge_array = np.column_stack([
        src[valid].astype(np.int64).to_numpy(),
        dst[valid].astype(np.int64).to_numpy(),
    ])

    G = nx.DiGraph()
    G.add_nodes_from(range(len(df)))
    G.add_edges_from(edge_array.tolist())

    meta = {
        "feature_cols": feature_cols,
        "id_col": "txId",
        "time_col": "time_step",
        "class_col": "class",
        "dataset_name": "elliptic",
        "N": len(df),
        "F": len(feature_cols),
    }

    shared.log.info(
        f"  Elliptic graph: {G.number_of_nodes():,} nodes | "
        f"{G.number_of_edges():,} edges | "
        f"avg degree={G.number_of_edges()/max(1, G.number_of_nodes()):.2f}"
    )
    ckpt.save_obj(cache_key, {"G": G, "feat_matrix": feat_matrix, "meta": meta})
    return G, feat_matrix, meta


def parse_args():
    p = argparse.ArgumentParser(
        description="Run the CryptoGraphNet benchmark on the public Elliptic dataset."
    )
    p.add_argument(
        "--dataset-dir",
        type=str,
        default=str(DEFAULT_DATASET_DIR),
        help="Path to the Elliptic dataset directory containing the 3 CSV files.",
    )
    p.add_argument(
        "--stage",
        choices=["all", "data", "graph", "train", "visualize", "paper"],
        default="all",
    )
    p.add_argument("--reset", type=str, default=None)
    p.add_argument("--models", nargs="+", choices=MODEL_CHOICES, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument(
        "--max-nodes",
        type=int,
        default=None,
        help="Optional truncation for debugging. Omit to use the full Elliptic dataset.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    shared = _load_shared_benchmark_module(SHARED_SCRIPT_PATH)
    dataset_tag = _configure_shared_runtime(shared, dataset_dir)
    ckpt = shared.Checkpoint()

    if args.reset:
        ckpt.clear(args.reset)
        shared.log.info(f"Reset checkpoint: '{args.reset}'")

    selected_models = [m for m in shared.MODELS if args.models is None or m in args.models]
    if args.seeds is None:
        run_seeds = [42]
    else:
        run_seeds = [int(s) for s in args.seeds]
    if args.stage == "paper" and args.seeds is None:
        run_seeds = [42, 52, 62, 72, 82]
        shared.log.info("No explicit Elliptic paper seeds supplied; defaulting to five seeds: 42, 52, 62, 72, 82")

    if args.stage != "paper" and len(run_seeds) == 1:
        shared.log.warning(
            "Single-seed Elliptic run. For publication-ready tables use "
            "`--stage paper` or provide multiple `--seeds`."
        )

    shared.log.info("=" * 60)
    shared.log.info(f"  Elliptic Benchmark Runner  |  stage={args.stage}")
    shared.log.info(f"  Dataset dir: {dataset_dir}")
    shared.log.info(f"  Dataset tag: {dataset_tag}")
    shared.log.info(f"  Shared pipeline version: {shared.PIPELINE_VERSION}")
    shared.log.info(f"  Models: {', '.join(selected_models)}")
    shared.log.info(f"  Seeds: {', '.join(map(str, run_seeds))}")
    shared.log.info("=" * 60)

    df = load_elliptic_dataset(shared, ckpt, dataset_dir, max_nodes=args.max_nodes)
    if args.stage == "data":
        shared.log.info("Stage 'data' complete.")
        return

    G, feat_matrix, meta = build_elliptic_graph(shared, df, ckpt, dataset_dir)
    if args.stage == "graph":
        shared.log.info("Stage 'graph' complete.")
        return

    dataset = shared.prepare_link_dataset(G, df, meta, ckpt)

    if args.stage == "paper":
        package = shared.run_paper_comparison_package(
            dataset, G, ckpt, selected_models=selected_models, seeds=run_seeds
        )
        shared.log.info(f"Elliptic paper package saved to: {package['out_dir']}")
        return

    primary_seed = run_seeds[0]
    all_results = {}
    if args.stage in ("train", "all"):
        all_results = shared.run_all_models(
            dataset, G, ckpt, selected_models=selected_models, run_seed=primary_seed
        )

    if args.stage in ("visualize", "all"):
        if not all_results:
            all_results = ckpt.load_obj(shared.seeded_versioned_key("all_models", primary_seed)) or {}
            for name in selected_models:
                if name not in all_results:
                    cached = ckpt.load_obj(shared.seeded_versioned_key(f"trained_{name}", primary_seed))
                    if cached is not None:
                        all_results[name] = cached
            dataset = ckpt.load_obj(shared.versioned_key("link_dataset"))
            graph_obj = ckpt.load_obj("graph_build")
            G = graph_obj["G"]
        shared.make_all_visualisations(all_results, dataset, G, ckpt)

    shared.log.info(f"Elliptic outputs saved to: {shared.CFG['output_dir']}")
    shared.log.info(f"Elliptic checkpoints saved to: {shared.CFG['checkpoint_dir']}")


if __name__ == "__main__":
    main()
