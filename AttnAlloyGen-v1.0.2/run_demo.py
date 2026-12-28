"""Run the offline inference workflows using the bundled checkpoints."""
from pathlib import Path
import os
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    scripts = ["demo.py", "analysis/acquire.py", "analysis/replay_weights.py",
               "analysis/shap_combinednet.py", "analysis/attention_viz.py"]
    for script in scripts:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, script], cwd=root, env=env, check=True)
    print("Finished. Outputs in", root / "results")


if __name__ == "__main__":
    main()
