"""
=============================================================================
  setup_env.py  —  One-click environment setup for the benchmark suite
  Run once:  python setup_env.py
=============================================================================
  This script:
    1. Checks Python + CUDA version
    2. Installs all required packages in the right order
    3. Verifies the installation
    4. Prints a ready-to-run command
=============================================================================
"""

import subprocess
import sys
import os

def run(cmd, desc=""):
    print(f"\n[SETUP] {desc or cmd}")
    result = subprocess.run(cmd, shell=True, check=False)
    if result.returncode != 0:
        print(f"  [WARNING] Command returned non-zero exit: {cmd}")
    return result.returncode == 0


def check_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA {torch.version.cuda} | "
                  f"{torch.cuda.get_device_name(0)}")
            return torch.version.cuda
        else:
            print("  ! CUDA not available — will use CPU")
            return None
    except ImportError:
        return None


print("=" * 60)
print("  CryptoGraphNet Benchmark — Environment Setup")
print("=" * 60)

py = sys.executable
pip = f'"{py}" -m pip'

# ── 1. Upgrade pip ────────────────────────────────────────────────────────
run(f"{pip} install --upgrade pip", "Upgrading pip")

# ── 2. PyTorch with CUDA 12.1 (RTX 4060) ─────────────────────────────────
print("\n[SETUP] Installing PyTorch 2.0.1 + CUDA 12.1 ...")
run(
    f'{pip} install torch torchvision '
    f'--index-url https://download.pytorch.org/whl/cu121',
    "PyTorch + CUDA 12.1"
)

# ── 3. PyTorch Geometric ──────────────────────────────────────────────────
# Detect the actual installed torch + CUDA versions so we fetch matching wheels
_torch_ver_result = subprocess.run(
    [py, "-c",
     "import torch; v=torch.__version__.split('+')[0]; "
     "c=torch.version.cuda or ''; "
     "print(v, c.replace('.',''))"],
    capture_output=True, text=True
)
if _torch_ver_result.returncode == 0:
    _parts = _torch_ver_result.stdout.strip().split()
    torch_tag = _parts[0]
    cuda_tag  = ("cu" + _parts[1]) if len(_parts) > 1 and _parts[1] else "cpu"
else:
    torch_tag = "2.7.1"
    cuda_tag  = "cu128"
print(f"[SETUP] Detected torch {torch_tag} + {cuda_tag} — using matching PyG wheels")
pyg_url = f"https://data.pyg.org/whl/torch-{torch_tag}+{cuda_tag}.html"

run(f'{pip} install torch_geometric', "torch_geometric base")
for pkg in ["torch_scatter", "torch_sparse", "torch_cluster"]:
    run(f'{pip} install {pkg} -f {pyg_url}', f"  {pkg}")

# ── 4. Core scientific packages ───────────────────────────────────────────
core_pkgs = [
    "numpy>=1.24",
    "pandas>=2.0",
    "scipy>=1.11",
    "scikit-learn>=1.3",
    "duckdb>=0.9.2",
]
run(f'{pip} install {" ".join(core_pkgs)}', "Core scientific packages")

# ── 5. Sketch library (BUDDY) ─────────────────────────────────────────────
run(f'{pip} install datasketch>=1.6', "datasketch (MinHash for BUDDY)")

# ── 6. Visualisation ──────────────────────────────────────────────────────
vis_pkgs = [
    "networkx>=3.1",
    "pyvis>=0.3.2",
    "matplotlib>=3.7",
    "seaborn>=0.13",
]
run(f'{pip} install {" ".join(vis_pkgs)}', "Visualisation packages")

# ── 7. Gravis (optional D3 graphs) ───────────────────────────────────────
run(f'{pip} install gravis', "Gravis D3 (optional)")

# ── 8. Verify ─────────────────────────────────────────────────────────────
print("\n[SETUP] Verifying installation ...")
checks = {
    "torch"         : "import torch; print(f'  torch {torch.__version__}')",
    "torch_geometric": "import torch_geometric; print(f'  pyg {torch_geometric.__version__}')",
    "duckdb"        : "import duckdb; print(f'  duckdb {duckdb.__version__}')",
    "networkx"      : "import networkx; print(f'  nx {networkx.__version__}')",
    "pyvis"         : "import pyvis; print(f'  pyvis OK')",
    "datasketch"    : "import datasketch; print(f'  datasketch OK')",
    "sklearn"       : "import sklearn; print(f'  sklearn {sklearn.__version__}')",
    "seaborn"       : "import seaborn; print(f'  seaborn {seaborn.__version__}')",
}
all_ok = True
for name, code in checks.items():
    result = subprocess.run(
        [py, "-c", code], capture_output=True, text=True
    )
    if result.returncode == 0:
        print(f"  ✓ {name}: {result.stdout.strip()}")
    else:
        print(f"  ✗ {name}: FAILED — {result.stderr.strip()[:80]}")
        all_ok = False

check_cuda()

# ── 9. Final instructions ─────────────────────────────────────────────────
print("\n" + "=" * 60)
if all_ok:
    print("  ✓ All packages installed successfully!")
else:
    print("  ! Some packages failed — check warnings above.")
print("""
  READY TO RUN:
  ─────────────
  # Full pipeline (data → graph → train → visualise):
  python scripts/run_benchmark.py --stage all

  # Resume interrupted run (auto-detects checkpoints):
  python scripts/run_benchmark.py --stage all

  # Only regenerate figures from cached results:
  python scripts/run_benchmark.py --stage visualize

  # Re-run only a specific step (e.g., force retrain BUDDY):
  python scripts/run_benchmark.py --stage train --reset trained_BUDDY

  # Results saved to:
  #   .\\benchmark_results\\
""")
print("=" * 60)
