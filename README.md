# CryptoGraphNet

Clean repository package for the CryptoGraphNet link-prediction project, including:

- the custom Bitcoin transaction dataset
- the public Elliptic Bitcoin dataset
- the benchmark runners for both datasets
- figure-generation and environment setup scripts

## Repository Layout

```text
CryptoGraphNet_GitHub_Clean/
├── datasets/
│   ├── custom/
│   │   └── Dataset.parquet
│   └── elliptic/
│       ├── elliptic_txs_classes.csv
│       ├── elliptic_txs_edgelist.csv
│       └── elliptic_txs_features.csv
├── docs/
│   ├── graph_lp_comparison.docx
│   └── paper_math_and_algorithm.md.pdf
├── scripts/
│   ├── setup_env.py
│   ├── run_benchmark.py
│   ├── run_benchmark_elliptic.py
│   └── paper_figures.py
├── requirements.txt
├── .gitignore
└── .gitattributes
```

## Datasets

- `datasets/custom/Dataset.parquet`: custom Bitcoin transaction dataset used by the main benchmark.
- `datasets/elliptic/`: public Elliptic dataset used by the separate Elliptic runner.

Because these dataset files are much larger than normal GitHub size limits, this repository is prepared for Git LFS.

## Quick Start

Install dependencies:

```powershell
python scripts/setup_env.py
```

Run the custom-dataset benchmark:

```powershell
python scripts/run_benchmark.py --stage all
```

Run the Elliptic benchmark:

```powershell
python scripts/run_benchmark_elliptic.py --stage paper --seeds 42
```

Generate paper figures:

```powershell
python scripts/paper_figures.py
```

## GitHub / LFS Notes

Before pushing to GitHub, enable LFS in this repository:

```powershell
git lfs install
```

The `.gitattributes` file already marks the dataset files for LFS tracking.

## Generated Artifacts

Benchmark outputs and caches are intentionally excluded from version control. When you run the scripts, they will create local folders such as:

- `benchmark_results/`
- `benchmark_checkpoints/`
- `benchmark_results_elliptic/`
- `benchmark_checkpoints_elliptic/`
- `figures/`
