"""
run_additional_seeds.py  —  drop into your CryptoGraphNet project folder and run:
  python run_additional_seeds.py --dataset elliptic
  python run_additional_seeds.py --dataset both
"""
import sys, argparse, importlib.util, glob
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXISTING_ELLIPTIC_SEEDS = [42, 52, 62, 72, 82]
EXISTING_CUSTOM_SEEDS   = [42]
NEW_ELLIPTIC_SEEDS      = [92, 102, 112, 122, 132]
NEW_CUSTOM_SEEDS        = [52, 62, 72]

# ── Locate the benchmark script ───────────────────────────────────────────────
def find_benchmark() -> Path:
    """Try several common filenames for the benchmark script."""
    candidates = [
        'run_benchmark.py',
        '2__run_benchmark.py',
        '2_run_benchmark.py',
        '3__run_benchmark_elliptic.py',
        '3_run_benchmark_elliptic.py',
    ]
    # Also pick up anything named *benchmark*.py in the project root
    candidates += [p.name for p in ROOT.glob('*benchmark*.py')]

    print(f'\nSearching for benchmark script in: {ROOT}')
    print(f'Python files found: {[p.name for p in ROOT.glob("*.py")]}')

    for name in candidates:
        path = ROOT / name
        if path.exists():
            print(f'  Found benchmark script: {path.name}')
            return path

    raise FileNotFoundError(
        f"\nCould not find a benchmark script in {ROOT}\n"
        f"Files ending in .py: {[p.name for p in ROOT.glob('*.py')]}\n\n"
        f"Please rename your benchmark script to 'run_benchmark.py' and retry.\n"
        f"Or run directly: python <your_benchmark_script>.py --stage paper "
        f"--seeds 42 52 62 72 82 92 102 112 122 132"
    )


def load_benchmark(path: Path):
    spec = importlib.util.spec_from_file_location('benchmark', path)
    bm   = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)
    return bm


def run_seeds(bm, dataset, G, ckpt, seeds, label):
    print(f'\n{"="*60}\n{label}: {len(seeds)} seeds: {seeds}\n{"="*60}')
    pkg = bm.run_paper_comparison_package(
        dataset, G, ckpt, selected_models=bm.MODELS, seeds=seeds
    )
    print(f'\n=== {label} ===')
    print(pkg['summary_pretty_df'].to_string(index=False))
    sig = pkg['significance_df']
    if not sig.empty:
        auc = sig[sig['Metric'] == 'AUC'][[
            'Baseline','Wins','Losses','MeanDelta',
            'WilcoxonP_Greater','HolmAdjustedP_Greater'
        ]]
        print('\n=== AUC WILCOXON ===')
        print(auc.to_string(index=False))
    print(f'\nTables saved: {pkg["out_dir"]}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['elliptic','custom','both'],
                        default='both')
    parser.add_argument('--benchmark', default=None,
                        help='Explicit path to your benchmark .py file '
                             '(auto-detected if omitted)')
    args = parser.parse_args()

    bm_path = Path(args.benchmark) if args.benchmark else find_benchmark()
    print(f'Loading benchmark from: {bm_path}')
    bm   = load_benchmark(bm_path)
    bm.setup_dirs()
    ckpt = bm.Checkpoint()

    print('Loading data (checkpoint used if already built) ...')
    df              = bm.load_dataset(ckpt)
    G, feat, meta   = bm.build_graph(df, ckpt)
    dataset         = bm.prepare_link_dataset(G, df, meta, ckpt)
    print('Data ready.')

    if args.dataset in ('elliptic', 'both'):
        run_seeds(bm, dataset, G, ckpt,
                  EXISTING_ELLIPTIC_SEEDS + NEW_ELLIPTIC_SEEDS,
                  'ELLIPTIC 10-SEED')

    if args.dataset in ('custom', 'both'):
        run_seeds(bm, dataset, G, ckpt,
                  EXISTING_CUSTOM_SEEDS + NEW_CUSTOM_SEEDS,
                  'CUSTOM 4-SEED')

    print('\nDone. Share the printed tables here and the paper will be updated.')

if __name__ == '__main__':
    main()