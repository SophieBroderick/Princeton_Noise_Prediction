"""Run the whole project end to end: data audit -> features -> models -> robustness -> surface -> figures.

    python run_all.py            # everything (about 3 minutes)
    python run_all.py --quick    # skip the long evaluation steps and reuse results/ if present
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [("Data audit", "scripts/00_audit_data.py", False),
         ("Build features", "scripts/01_build_features.py", False),
         ("Train & evaluate models", "scripts/02_evaluate_models.py", True),
         ("Robustness checks", "scripts/03_robustness_checks.py", True),
         ("Prediction surface", "scripts/04_predict_surface.py", False),
         ("Figures", "figures/code/run_all_figures.py", False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the long evaluation steps (needs existing results/)")
    args = ap.parse_args()
    for name, script, slow in STEPS:
        if args.quick and slow:
            print(f"-- skipping: {name}")
            continue
        print(f"\n== {name} ==")
        t0 = time.time()
        subprocess.run([sys.executable, str(ROOT / script)], check=True, cwd=ROOT)
        print(f"   done in {time.time() - t0:.0f}s")
    print("\nAll finished. See results/, figures/png and figures/svg.")


if __name__ == "__main__":
    main()
